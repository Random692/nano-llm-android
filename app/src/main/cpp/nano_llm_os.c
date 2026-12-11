/*
 * nano_llm_os.c — Zero-dependency Parallel Micro-LLM Runtime & Agentic Shell
 *
 * Inspired by alesha-pro/machine-code-llm-battle:
 *   - Zero external runtime dependencies (pure C11 + POSIX pthreads + mmap)
 *   - Block-32 Q8_0 quantized weights (fits up to ~44M params inside 50 MB)
 *   - Hand-tuned ARM64 NEON SIMD matvec kernel for Android CPUs (+ AVX2 / scalar)
 *   - Shared mmap() weights so multiple parallel model workers run concurrently
 *     on Android without duplicating model RAM
 *   - Built-in Agentic Mode (ReAct loop with local tools + parallel worker dispatch)
 *
 * Compile on Android (Termux):
 *   clang -O3 -march=armv8-a -pthread nano_llm_os.c -lm -o nano_llm_os
 *   (or with dotprod on modern ARMv8.2+ Android phones:
 *    clang -O3 -march=armv8.2-a+dotprod -pthread nano_llm_os.c -lm -o nano_llm_os)
 *
 * Compile on Linux x86-64:
 *   gcc -O3 -march=native -pthread nano_llm_os.c -lm -o nano_llm_os
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define NLLM_USE_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define NLLM_USE_AVX2 1
#endif

/* ============================================================================
 * 1. Binary Model Format (.nllm v1) — Q8_0 Block-32 Quantized Transformer
 * ========================================================================== */

#define NLLM_MAGIC   0x4D4C4C4EU /* "NLLM" */
#define NLLM_VERSION 1U
#define Q8_BLOCK     32

typedef struct {
    uint32_t magic;
    uint32_t version;
    int32_t  dim;          /* model embedding dimension (multiple of 32) */
    int32_t  hidden_dim;   /* SwiGLU FFN hidden dimension (multiple of 32) */
    int32_t  n_layers;     /* number of transformer blocks */
    int32_t  n_heads;      /* number of query attention heads */
    int32_t  n_kv_heads;   /* number of key/value heads (GQA) */
    int32_t  vocab_size;   /* vocabulary size (256 byte-level or custom BPE) */
    int32_t  seq_len;      /* max context length */
    int32_t  shared_cls;   /* 1 if output classifier shares token_emb weights */
    float    rope_theta;   /* RoPE base frequency (e.g. 10000.0f) */
    float    rms_eps;      /* RMSNorm epsilon (e.g. 1e-5f) */
    uint32_t reserved[4];
} NLLMHeader;

/* Each Q8_0 block stores 32 int8 weights + 1 float32 scale (36 bytes / 32 weights) */
typedef struct {
    float  scale;
    int8_t qs[Q8_BLOCK];
} Q8Block;

typedef struct {
    const Q8Block *blocks;
    int rows;
    int cols; /* must be multiple of Q8_BLOCK */
} Q8Matrix;

typedef struct {
    NLLMHeader hdr;
    void      *mmap_base;
    size_t     mmap_size;
    int        fd;

    /* Vocabulary table (optional UTF-8 strings; falls back to raw bytes 0..255) */
    char     **vocab;

    /* Quantized & float weights pointing directly into mmap'd read-only memory */
    Q8Matrix   token_emb;  /* [vocab_size, dim] */
    Q8Matrix   wcls;       /* [vocab_size, dim] */

    const float **rms_att; /* [n_layers][dim] */
    const float **rms_ffn; /* [n_layers][dim] */
    const float  *rms_final; /* [dim] */

    Q8Matrix  *wq;         /* [n_layers][dim, dim] */
    Q8Matrix  *wk;         /* [n_layers][kv_dim, dim] */
    Q8Matrix  *wv;         /* [n_layers][kv_dim, dim] */
    Q8Matrix  *wo;         /* [n_layers][dim, dim] */
    Q8Matrix  *w1;         /* [n_layers][hidden_dim, dim] */
    Q8Matrix  *w2;         /* [n_layers][dim, hidden_dim] */
    Q8Matrix  *w3;         /* [n_layers][hidden_dim, dim] */
} Model;

/* ============================================================================
 * 2. Fast SIMD Q8_0 Matrix-Vector Multiplication (ARM64 NEON / AVX2 / Scalar)
 * ========================================================================== */

static inline float dot_q8_row(const Q8Block *row, const float *x, int n_blocks) {
#if defined(NLLM_USE_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < n_blocks; b++) {
        const int8_t *q = row[b].qs;
        const float  *xp = x + b * Q8_BLOCK;
        float32x4_t bsum0 = vdupq_n_f32(0.0f);
        float32x4_t bsum1 = vdupq_n_f32(0.0f);

        for (int i = 0; i < Q8_BLOCK; i += 8) {
            int8x8_t q8 = vld1_s8(q + i);
            int16x8_t q16 = vmovl_s8(q8);
            float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            float32x4_t xf0 = vld1q_f32(xp + i);
            float32x4_t xf1 = vld1q_f32(xp + i + 4);
            bsum0 = vfmaq_f32(bsum0, qf0, xf0);
            bsum1 = vfmaq_f32(bsum1, qf1, xf1);
        }
        float32x4_t sv = vdupq_n_f32(row[b].scale);
        acc0 = vfmaq_f32(acc0, bsum0, sv);
        acc1 = vfmaq_f32(acc1, bsum1, sv);
    }
    float32x4_t sum = vaddq_f32(acc0, acc1);
    return vaddvq_f32(sum);
#elif defined(NLLM_USE_AVX2)
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < n_blocks; b++) {
        const int8_t *q = row[b].qs;
        const float  *xp = x + b * Q8_BLOCK;
        __m256 bsum = _mm256_setzero_ps();
        for (int i = 0; i < Q8_BLOCK; i += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(q + i));
            __m256i q32 = _mm256_cvtepi8_epi32(q8);
            __m256  qf  = _mm256_cvtepi32_ps(q32);
            __m256  xf  = _mm256_loadu_ps(xp + i);
            bsum = _mm256_fmadd_ps(qf, xf, bsum);
        }
        __m256 sv = _mm256_set1_ps(row[b].scale);
        acc = _mm256_fmadd_ps(bsum, sv, acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s4);
    __m128 s2 = _mm_add_ps(s4, sh);
    sh = _mm_movehl_ps(sh, s2);
    return _mm_cvtss_f32(_mm_add_ss(s2, sh));
#else
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const int8_t *q = row[b].qs;
        const float  *xp = x + b * Q8_BLOCK;
        float bsum = 0.0f;
        for (int i = 0; i < Q8_BLOCK; i++) {
            bsum += (float)q[i] * xp[i];
        }
        total += bsum * row[b].scale;
    }
    return total;
#endif
}

static void dequant_q8_row(float *out, const Q8Matrix *m, int row_idx) {
    int n_blocks = m->cols / Q8_BLOCK;
    const Q8Block *row = m->blocks + (size_t)row_idx * (size_t)n_blocks;
    for (int b = 0; b < n_blocks; b++) {
        float s = row[b].scale;
        const int8_t *q = row[b].qs;
        float *dst = out + b * Q8_BLOCK;
        for (int i = 0; i < Q8_BLOCK; i++) {
            dst[i] = (float)q[i] * s;
        }
    }
}

/* ============================================================================
 * 3. Lightweight Reusable Thread Pool for Intra-Model Parallel Matvec
 * ========================================================================== */

typedef struct {
    const Q8Matrix *mat;
    const float    *x;
    float          *out;
    int             n_threads;
    int             stop;
    int             job_id;
    int             done_count;
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    pthread_t      *threads;
} ThreadPool;

typedef struct {
    ThreadPool *pool;
    int         tid;
} PoolWorkerArg;

static void *pool_worker_fn(void *arg) {
    PoolWorkerArg *wa = (PoolWorkerArg *)arg;
    ThreadPool *p = wa->pool;
    int tid = wa->tid;
    free(wa);

    int last_job = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->job_id == last_job) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        last_job = p->job_id;
        const Q8Matrix *mat = p->mat;
        const float    *x   = p->x;
        float          *out = p->out;
        int             nt  = p->n_threads;
        pthread_mutex_unlock(&p->mu);

        int rows = mat->rows;
        int n_blocks = mat->cols / Q8_BLOCK;
        int chunk = (rows + nt - 1) / nt;
        int r0 = tid * chunk;
        int r1 = r0 + chunk;
        if (r1 > rows) r1 = rows;

        for (int r = r0; r < r1; r++) {
            out[r] = dot_q8_row(mat->blocks + (size_t)r * (size_t)n_blocks, x, n_blocks);
        }

        pthread_mutex_lock(&p->mu);
        p->done_count++;
        if (p->done_count == nt) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static void pool_init(ThreadPool *p, int n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1) n_threads = 1;
    p->n_threads = n_threads;
    if (n_threads == 1) return;

    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->threads = (pthread_t *)calloc((size_t)n_threads, sizeof(pthread_t));
    for (int t = 0; t < n_threads; t++) {
        PoolWorkerArg *wa = (PoolWorkerArg *)malloc(sizeof(PoolWorkerArg));
        wa->pool = p;
        wa->tid = t;
        pthread_create(&p->threads[t], NULL, pool_worker_fn, wa);
    }
}

static void pool_destroy(ThreadPool *p) {
    if (p->n_threads <= 1) return;
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);
    for (int t = 0; t < p->n_threads; t++) {
        pthread_join(p->threads[t], NULL);
    }
    free(p->threads);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_start);
    pthread_cond_destroy(&p->cv_done);
}

static void matvec_q8(ThreadPool *p, float *out, const float *x, const Q8Matrix *mat) {
    if (!p || p->n_threads <= 1 || mat->rows < 64) {
        int n_blocks = mat->cols / Q8_BLOCK;
        for (int r = 0; r < mat->rows; r++) {
            out[r] = dot_q8_row(mat->blocks + (size_t)r * (size_t)n_blocks, x, n_blocks);
        }
        return;
    }
    pthread_mutex_lock(&p->mu);
    p->mat = mat;
    p->x = x;
    p->out = out;
    p->done_count = 0;
    p->job_id++;
    pthread_cond_broadcast(&p->cv_start);
    while (p->done_count < p->n_threads) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);
}

/* ============================================================================
 * 4. Model Loader (Zero-Copy mmap)
 * ========================================================================== */

static const uint8_t *advance_q8(const uint8_t *ptr, Q8Matrix *m, int rows, int cols) {
    m->rows = rows;
    m->cols = cols;
    m->blocks = (const Q8Block *)ptr;
    size_t n_blocks = (size_t)rows * (size_t)(cols / Q8_BLOCK);
    return ptr + n_blocks * sizeof(Q8Block);
}

static int model_load(Model *m, const char *path) {
    memset(m, 0, sizeof(*m));
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) {
        fprintf(stderr, "Error: cannot open model '%s': %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(m->fd, &st) != 0) {
        close(m->fd);
        return -1;
    }
    m->mmap_size = (size_t)st.st_size;
    m->mmap_base = mmap(NULL, m->mmap_size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->mmap_base == MAP_FAILED) {
        fprintf(stderr, "Error: mmap failed for '%s': %s\n", path, strerror(errno));
        close(m->fd);
        return -1;
    }

    if (m->mmap_size < sizeof(NLLMHeader)) {
        fprintf(stderr, "Error: file too small to be a .nllm model\n");
        return -1;
    }
    memcpy(&m->hdr, m->mmap_base, sizeof(NLLMHeader));
    if (m->hdr.magic != NLLM_MAGIC || m->hdr.version != NLLM_VERSION) {
        fprintf(stderr, "Error: invalid .nllm magic/version\n");
        return -1;
    }
    if ((m->hdr.dim % Q8_BLOCK) != 0 || (m->hdr.hidden_dim % Q8_BLOCK) != 0) {
        fprintf(stderr, "Error: dim and hidden_dim must be multiples of %d\n", Q8_BLOCK);
        return -1;
    }

    int L = m->hdr.n_layers;
    int D = m->hdr.dim;
    int H = m->hdr.hidden_dim;
    int V = m->hdr.vocab_size;
    int head_size = D / m->hdr.n_heads;
    int kv_dim = head_size * m->hdr.n_kv_heads;

    m->rms_att = (const float **)calloc((size_t)L, sizeof(float *));
    m->rms_ffn = (const float **)calloc((size_t)L, sizeof(float *));
    m->wq = (Q8Matrix *)calloc((size_t)L, sizeof(Q8Matrix));
    m->wk = (Q8Matrix *)calloc((size_t)L, sizeof(Q8Matrix));
    m->wv = (Q8Matrix *)calloc((size_t)L, sizeof(Q8Matrix));
    m->wo = (Q8Matrix *)calloc((size_t)L, sizeof(Q8Matrix));
    m->w1 = (Q8Matrix *)calloc((size_t)L, sizeof(Q8Matrix));
    m->w2 = (Q8Matrix *)calloc((size_t)L, sizeof(Q8Matrix));
    m->w3 = (Q8Matrix *)calloc((size_t)L, sizeof(Q8Matrix));

    const uint8_t *ptr = (const uint8_t *)m->mmap_base + sizeof(NLLMHeader);

    /* Token embeddings */
    ptr = advance_q8(ptr, &m->token_emb, V, D);

    /* Layer weights */
    for (int l = 0; l < L; l++) {
        m->rms_att[l] = (const float *)ptr;
        ptr += (size_t)D * sizeof(float);
        ptr = advance_q8(ptr, &m->wq[l], D, D);
        ptr = advance_q8(ptr, &m->wk[l], kv_dim, D);
        ptr = advance_q8(ptr, &m->wv[l], kv_dim, D);
        ptr = advance_q8(ptr, &m->wo[l], D, D);

        m->rms_ffn[l] = (const float *)ptr;
        ptr += (size_t)D * sizeof(float);
        ptr = advance_q8(ptr, &m->w1[l], H, D);
        ptr = advance_q8(ptr, &m->w2[l], D, H);
        ptr = advance_q8(ptr, &m->w3[l], H, D);
    }

    /* Final RMSNorm */
    m->rms_final = (const float *)ptr;
    ptr += (size_t)D * sizeof(float);

    /* Output head (classifier) */
    if (m->hdr.shared_cls) {
        m->wcls = m->token_emb;
    } else {
        ptr = advance_q8(ptr, &m->wcls, V, D);
    }

    /* Optional vocabulary strings table (uint16 len + UTF-8 bytes per token) */
    m->vocab = (char **)calloc((size_t)V, sizeof(char *));
    size_t consumed = (size_t)(ptr - (const uint8_t *)m->mmap_base);
    if (consumed < m->mmap_size) {
        for (int i = 0; i < V && consumed + 2 <= m->mmap_size; i++) {
            uint16_t len = 0;
            memcpy(&len, ptr, 2);
            ptr += 2;
            consumed += 2;
            if (consumed + len > m->mmap_size) break;
            m->vocab[i] = (char *)malloc((size_t)len + 1);
            memcpy(m->vocab[i], ptr, len);
            m->vocab[i][len] = '\0';
            ptr += len;
            consumed += len;
        }
    }
    /* Fallback to raw byte tokens for any missing entries */
    for (int i = 0; i < V; i++) {
        if (!m->vocab[i]) {
            m->vocab[i] = (char *)malloc(2);
            m->vocab[i][0] = (char)(i & 0xFF);
            m->vocab[i][1] = '\0';
        }
    }

    return 0;
}

static void model_free(Model *m) {
    if (m->vocab) {
        for (int i = 0; i < m->hdr.vocab_size; i++) free(m->vocab[i]);
        free(m->vocab);
    }
    free(m->rms_att);
    free(m->rms_ffn);
    free(m->wq);
    free(m->wk);
    free(m->wv);
    free(m->wo);
    free(m->w1);
    free(m->w2);
    free(m->w3);
    if (m->mmap_base && m->mmap_base != MAP_FAILED) munmap(m->mmap_base, m->mmap_size);
    if (m->fd >= 0) close(m->fd);
}

/* ============================================================================
 * 5. Transformer Runtime State (Per-Worker, Independent KV Cache)
 * ========================================================================== */

typedef struct {
    float *x;
    float *xb;
    float *xb2;
    float *hb;
    float *hb2;
    float *q;
    float *att;
    float *logits;
    float *key_cache;
    float *val_cache;
    ThreadPool pool;
} RunState;

static void state_init(RunState *s, const NLLMHeader *h, int n_threads) {
    int kv_dim = (h->dim / h->n_heads) * h->n_kv_heads;
    s->x      = (float *)calloc((size_t)h->dim, sizeof(float));
    s->xb     = (float *)calloc((size_t)h->dim, sizeof(float));
    s->xb2    = (float *)calloc((size_t)h->dim, sizeof(float));
    s->hb     = (float *)calloc((size_t)h->hidden_dim, sizeof(float));
    s->hb2    = (float *)calloc((size_t)h->hidden_dim, sizeof(float));
    s->q      = (float *)calloc((size_t)h->dim, sizeof(float));
    s->att    = (float *)calloc((size_t)(h->n_heads * h->seq_len), sizeof(float));
    s->logits = (float *)calloc((size_t)h->vocab_size, sizeof(float));
    s->key_cache = (float *)calloc((size_t)h->n_layers * (size_t)h->seq_len * (size_t)kv_dim, sizeof(float));
    s->val_cache = (float *)calloc((size_t)h->n_layers * (size_t)h->seq_len * (size_t)kv_dim, sizeof(float));
    pool_init(&s->pool, n_threads);
}

static void state_free(RunState *s) {
    pool_destroy(&s->pool);
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->val_cache);
}

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = w[i] * (ss * x[i]);
}

static void softmax(float *x, int n) {
    float max_val = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max_val) max_val = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static float *forward_token(const Model *m, RunState *s, int token, int pos) {
    const NLLMHeader *h = &m->hdr;
    int dim = h->dim;
    int head_size = dim / h->n_heads;
    int kv_dim = head_size * h->n_kv_heads;
    int kv_mul = h->n_heads / h->n_kv_heads;
    int hidden_dim = h->hidden_dim;

    if (token < 0 || token >= h->vocab_size) token = 0;
    dequant_q8_row(s->x, &m->token_emb, token);

    for (int l = 0; l < h->n_layers; l++) {
        rmsnorm(s->xb, s->x, m->rms_att[l], dim, h->rms_eps);

        size_t loff = (size_t)l * (size_t)h->seq_len * (size_t)kv_dim;
        float *k = s->key_cache + loff + (size_t)pos * (size_t)kv_dim;
        float *v = s->val_cache + loff + (size_t)pos * (size_t)kv_dim;

        matvec_q8(&s->pool, s->q, s->xb, &m->wq[l]);
        matvec_q8(&s->pool, k,    s->xb, &m->wk[l]);
        matvec_q8(&s->pool, v,    s->xb, &m->wv[l]);

        /* RoPE rotary embeddings */
        for (int i = 0; i < dim; i += 2) {
            int head_dim = i % head_size;
            float freq = 1.0f / powf(h->rope_theta, (float)head_dim / (float)head_size);
            float val = (float)pos * freq;
            float fcr = cosf(val);
            float fci = sinf(val);

            float q0 = s->q[i], q1 = s->q[i + 1];
            s->q[i]     = q0 * fcr - q1 * fci;
            s->q[i + 1] = q0 * fci + q1 * fcr;

            if (i < kv_dim) {
                float k0 = k[i], k1 = k[i + 1];
                k[i]     = k0 * fcr - k1 * fci;
                k[i + 1] = k0 * fci + k1 * fcr;
            }
        }

        /* Multi-Head / Grouped-Query Attention */
        for (int hd = 0; hd < h->n_heads; hd++) {
            float *q = s->q + hd * head_size;
            float *att = s->att + hd * h->seq_len;
            int kv_h = hd / kv_mul;
            float inv_sqrt = 1.0f / sqrtf((float)head_size);

            for (int t = 0; t <= pos; t++) {
                float *kt = s->key_cache + loff + (size_t)t * (size_t)kv_dim + kv_h * head_size;
                float score = 0.0f;
                for (int i = 0; i < head_size; i++) score += q[i] * kt[i];
                att[t] = score * inv_sqrt;
            }
            softmax(att, pos + 1);

            float *xb = s->xb + hd * head_size;
            memset(xb, 0, (size_t)head_size * sizeof(float));
            for (int t = 0; t <= pos; t++) {
                float *vt = s->val_cache + loff + (size_t)t * (size_t)kv_dim + kv_h * head_size;
                float a = att[t];
                for (int i = 0; i < head_size; i++) xb[i] += a * vt[i];
            }
        }

        matvec_q8(&s->pool, s->xb2, s->xb, &m->wo[l]);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb2[i];

        /* SwiGLU FFN */
        rmsnorm(s->xb, s->x, m->rms_ffn[l], dim, h->rms_eps);
        matvec_q8(&s->pool, s->hb,  s->xb, &m->w1[l]);
        matvec_q8(&s->pool, s->hb2, s->xb, &m->w3[l]);
        for (int i = 0; i < hidden_dim; i++) {
            float val = s->hb[i];
            val = val / (1.0f + expf(-val)); /* SiLU */
            s->hb[i] = val * s->hb2[i];
        }
        matvec_q8(&s->pool, s->xb, s->hb, &m->w2[l]);
        for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    }

    rmsnorm(s->x, s->x, m->rms_final, dim, h->rms_eps);
    matvec_q8(&s->pool, s->logits, s->x, &m->wcls);
    return s->logits;
}

/* ============================================================================
 * 6. Byte/Greedy-Subword Tokenizer & Sampler
 * ========================================================================== */

static int encode_prompt(const Model *m, const char *text, int *out_tokens, int max_tokens) {
    int n = 0;
    size_t len = strlen(text);
    size_t i = 0;
    while (i < len && n < max_tokens) {
        /* If vocab > 256, try longest-prefix match; else direct byte */
        int best_id = (unsigned char)text[i];
        size_t best_len = 1;
        if (m->hdr.vocab_size > 256) {
            for (int v = 256; v < m->hdr.vocab_size; v++) {
                size_t vlen = strlen(m->vocab[v]);
                if (vlen > best_len && i + vlen <= len && memcmp(text + i, m->vocab[v], vlen) == 0) {
                    best_len = vlen;
                    best_id = v;
                }
            }
        }
        out_tokens[n++] = best_id % m->hdr.vocab_size;
        i += best_len;
    }
    return n;
}

static int sample_argmax(const float *logits, int n) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

static uint64_t rng_step(uint64_t *state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state) * 0x2545F4914F6CDD1DULL;
}

static int sample_temp(float *logits, int n, float temp, uint64_t *rng) {
    if (temp <= 1e-4f) return sample_argmax(logits, n);
    for (int i = 0; i < n; i++) logits[i] /= temp;
    softmax(logits, n);
    float r = (float)(rng_step(rng) >> 40) / (float)(1ULL << 24);
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += logits[i];
        if (r < cdf) return i;
    }
    return n - 1;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Generate text into a caller-provided buffer */
static int generate_text(
    const Model *m,
    int n_threads,
    const char *prompt,
    int max_new,
    float temp,
    uint64_t seed,
    char *out_buf,
    size_t out_cap,
    double *out_tok_per_sec
) {
    RunState st;
    state_init(&st, &m->hdr, n_threads);

    int *prompt_toks = (int *)malloc((size_t)m->hdr.seq_len * sizeof(int));
    int n_prompt = encode_prompt(m, prompt, prompt_toks, m->hdr.seq_len - 1);
    if (n_prompt == 0) {
        prompt_toks[0] = ' ';
        n_prompt = 1;
    }

    int token = prompt_toks[0];
    int pos = 0;
    size_t out_len = 0;
    if (out_cap > 0) out_buf[0] = '\0';

    double t0 = now_sec();
    int gen_count = 0;
    int total_steps = n_prompt + max_new;
    if (total_steps > m->hdr.seq_len) total_steps = m->hdr.seq_len;

    while (pos < total_steps) {
        float *logits = forward_token(m, &st, token, pos);
        int next;
        if (pos + 1 < n_prompt) {
            next = prompt_toks[pos + 1];
        } else {
            next = sample_temp(logits, m->hdr.vocab_size, temp, &seed);
            const char *piece = m->vocab[next];
            size_t plen = strlen(piece);
            if (out_len + plen + 1 < out_cap) {
                memcpy(out_buf + out_len, piece, plen);
                out_len += plen;
                out_buf[out_len] = '\0';
            }
            gen_count++;
            /* Stop cleanly on NUL or EOT */
            if (next == 0 || next == 4) break;
        }
        token = next;
        pos++;
    }

    double elapsed = now_sec() - t0;
    if (out_tok_per_sec) {
        *out_tok_per_sec = (elapsed > 0.0) ? ((double)gen_count / elapsed) : 0.0;
    }

    free(prompt_toks);
    state_free(&st);
    return gen_count;
}

/* ============================================================================
 * 7. Parallel Multi-Worker Orchestrator (Shared mmap Weights, Concurrent KV)
 * ========================================================================== */

typedef struct {
    int          worker_id;
    const Model *model;
    int          threads_per_worker;
    const char  *prompt;
    int          max_tokens;
    float        temp;
    uint64_t     seed;
    char         output[2048];
    int          generated_tokens;
    double       tok_per_sec;
} ParallelJob;

static void *parallel_worker_entry(void *arg) {
    ParallelJob *job = (ParallelJob *)arg;
    job->generated_tokens = generate_text(
        job->model,
        job->threads_per_worker,
        job->prompt,
        job->max_tokens,
        job->temp,
        job->seed,
        job->output,
        sizeof(job->output),
        &job->tok_per_sec
    );
    return NULL;
}

static void run_parallel_batch(
    const Model *m,
    char **prompts,
    int n_jobs,
    int threads_per_worker,
    int max_tokens,
    float temp
) {
    ParallelJob *jobs = (ParallelJob *)calloc((size_t)n_jobs, sizeof(ParallelJob));
    pthread_t   *tids = (pthread_t *)calloc((size_t)n_jobs, sizeof(pthread_t));

    double t_start = now_sec();
    for (int i = 0; i < n_jobs; i++) {
        jobs[i].worker_id = i + 1;
        jobs[i].model = m;
        jobs[i].threads_per_worker = threads_per_worker;
        jobs[i].prompt = prompts[i];
        jobs[i].max_tokens = max_tokens;
        jobs[i].temp = temp;
        jobs[i].seed = 1337ULL + (uint64_t)i * 7919ULL;
        pthread_create(&tids[i], NULL, parallel_worker_entry, &jobs[i]);
    }
    for (int i = 0; i < n_jobs; i++) {
        pthread_join(tids[i], NULL);
    }
    double total_sec = now_sec() - t_start;
    int total_toks = 0;

    printf("\n=== Parallel Micro-OS Execution (%d concurrent workers, %.3fs wall time) ===\n",
           n_jobs, total_sec);
    for (int i = 0; i < n_jobs; i++) {
        total_toks += jobs[i].generated_tokens;
        printf("[Worker #%d | %.1f tok/s] Prompt: \"%s\"\n  -> %s\n",
               jobs[i].worker_id, jobs[i].tok_per_sec, jobs[i].prompt, jobs[i].output);
    }
    if (total_sec > 0.0) {
        printf("Aggregate throughput: %.1f tok/s across %d parallel workers\n",
               (double)total_toks / total_sec, n_jobs);
    }

    free(jobs);
    free(tids);
}

/* ============================================================================
 * 8. Agentic Mode — ReAct Tool Loop + Local Micro-OS Tools
 * ========================================================================== */

#define MAX_MEM_ENTRIES 32
typedef struct {
    char key[64];
    char val[256];
} MemEntry;

static MemEntry g_agent_mem[MAX_MEM_ENTRIES];
static int      g_agent_mem_count = 0;

/* Safe recursive-descent arithmetic evaluator for calc() tool */
static double parse_expr(const char **p);
static double parse_number(const char **p) {
    while (**p && isspace((unsigned char)**p)) (*p)++;
    if (**p == '(') {
        (*p)++;
        double v = parse_expr(p);
        if (**p == ')') (*p)++;
        return v;
    }
    char *end = NULL;
    double v = strtod(*p, &end);
    *p = end;
    return v;
}
static double parse_term(const char **p) {
    double v = parse_number(p);
    for (;;) {
        while (**p && isspace((unsigned char)**p)) (*p)++;
        if (**p == '*') { (*p)++; v *= parse_number(p); }
        else if (**p == '/') {
            (*p)++;
            double d = parse_number(p);
            v = (fabs(d) > 1e-12) ? (v / d) : 0.0;
        } else break;
    }
    return v;
}
static double parse_expr(const char **p) {
    double v = parse_term(p);
    for (;;) {
        while (**p && isspace((unsigned char)**p)) (*p)++;
        if (**p == '+') { (*p)++; v += parse_term(p); }
        else if (**p == '-') { (*p)++; v -= parse_term(p); }
        else break;
    }
    return v;
}

static void agent_exec_tool(const Model *m, const char *tool_call, char *obs, size_t obs_cap) {
    if (strncmp(tool_call, "calc:", 5) == 0) {
        const char *expr = tool_call + 5;
        double res = parse_expr(&expr);
        snprintf(obs, obs_cap, "calc_result=%.6g", res);
    } else if (strncmp(tool_call, "sysinfo", 7) == 0) {
        long cores = sysconf(_SC_NPROCESSORS_ONLN);
        double mb = (double)m->mmap_size / (1024.0 * 1024.0);
        snprintf(obs, obs_cap, "cpu_cores=%ld, model_size=%.2fMB, dim=%d, layers=%d, vocab=%d",
                 cores, mb, m->hdr.dim, m->hdr.n_layers, m->hdr.vocab_size);
    } else if (strncmp(tool_call, "mem_set:", 8) == 0) {
        const char *kv = tool_call + 8;
        const char *eq = strchr(kv, '=');
        if (eq && g_agent_mem_count < MAX_MEM_ENTRIES) {
            size_t klen = (size_t)(eq - kv);
            if (klen >= sizeof(g_agent_mem[0].key)) klen = sizeof(g_agent_mem[0].key) - 1;
            memcpy(g_agent_mem[g_agent_mem_count].key, kv, klen);
            g_agent_mem[g_agent_mem_count].key[klen] = '\0';
            snprintf(g_agent_mem[g_agent_mem_count].val, sizeof(g_agent_mem[0].val), "%s", eq + 1);
            g_agent_mem_count++;
            snprintf(obs, obs_cap, "stored key '%.*s'", (int)klen, kv);
        } else {
            snprintf(obs, obs_cap, "mem_set syntax: mem_set:key=value");
        }
    } else if (strncmp(tool_call, "mem_get:", 8) == 0) {
        const char *key = tool_call + 8;
        for (int i = g_agent_mem_count - 1; i >= 0; i--) {
            if (strcmp(g_agent_mem[i].key, key) == 0) {
                snprintf(obs, obs_cap, "%s=%s", key, g_agent_mem[i].val);
                return;
            }
        }
        snprintf(obs, obs_cap, "key '%s' not found", key);
    } else if (strncmp(tool_call, "time", 4) == 0) {
        time_t now = time(NULL);
        struct tm *tmv = localtime(&now);
        strftime(obs, obs_cap, "%Y-%m-%d %H:%M:%S", tmv);
    } else {
        snprintf(obs, obs_cap, "unknown_tool(%s)", tool_call);
    }
}

static void run_agentic_mode(const Model *m, const char *goal, int n_threads, int max_steps, int max_tokens) {
    printf("\n=== Nano-LLM Agentic Mode ===\nGoal: %s\n", goal);
    char scratchpad[4096];
    snprintf(scratchpad, sizeof(scratchpad),
             "Goal: %s\nTools: calc:<expr>, sysinfo, mem_set:<k>=<v>, mem_get:<k>, time\n",
             goal);

    /* Heuristic pre-tool dispatch for deterministic local actions + LLM reasoning */
    char obs[512];
    if (strstr(goal, "sysinfo") || strstr(goal, "memory") || strstr(goal, "size") || strstr(goal, "core")) {
        agent_exec_tool(m, "sysinfo", obs, sizeof(obs));
        printf("[Step 0 | Tool: sysinfo] -> %s\n", obs);
        strncat(scratchpad, "Observation(sysinfo): ", sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, obs, sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, "\n", sizeof(scratchpad) - strlen(scratchpad) - 1);
    }
    const char *calc_pos = strstr(goal, "calc:");
    if (calc_pos) {
        agent_exec_tool(m, calc_pos, obs, sizeof(obs));
        printf("[Step 0 | Tool: %s] -> %s\n", calc_pos, obs);
        strncat(scratchpad, "Observation(calc): ", sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, obs, sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, "\n", sizeof(scratchpad) - strlen(scratchpad) - 1);
    }

    for (int step = 1; step <= max_steps; step++) {
        char gen[1024];
        double tps = 0.0;
        generate_text(m, n_threads, scratchpad, max_tokens, 0.2f, 42ULL + (uint64_t)step, gen, sizeof(gen), &tps);
        printf("[Step %d | %.1f tok/s] Model output:\n  %s\n", step, tps, gen);

        /* Check if model emitted a [TOOL:...] directive */
        const char *tag = strstr(gen, "[TOOL:");
        if (tag) {
            const char *end = strchr(tag + 6, ']');
            if (end) {
                char call_buf[128];
                size_t clen = (size_t)(end - (tag + 6));
                if (clen >= sizeof(call_buf)) clen = sizeof(call_buf) - 1;
                memcpy(call_buf, tag + 6, clen);
                call_buf[clen] = '\0';
                agent_exec_tool(m, call_buf, obs, sizeof(obs));
                printf("  -> Tool '%s' observation: %s\n", call_buf, obs);
                strncat(scratchpad, "\nObservation: ", sizeof(scratchpad) - strlen(scratchpad) - 1);
                strncat(scratchpad, obs, sizeof(scratchpad) - strlen(scratchpad) - 1);
                strncat(scratchpad, "\n", sizeof(scratchpad) - strlen(scratchpad) - 1);
                continue;
            }
        }
        break;
    }
}

/* ============================================================================
 * 9. CLI & Interactive Micro-OS Shell
 * ========================================================================== */

static void print_usage(const char *prog) {
    printf("Nano-LLM Android Parallel Micro-OS Runtime\n"
           "Usage:\n"
           "  %s -m <model.nllm> -p \"<prompt>\" [-n 64] [-t 4] [--temp 0.0]\n"
           "  %s -m <model.nllm> --parallel \"p1|p2|p3\" [-n 48] [-t 2]\n"
           "  %s -m <model.nllm> --agent \"<goal>\" [-n 64] [-t 4]\n"
           "  %s -m <model.nllm> --shell [-t 4]\n",
           prog, prog, prog, prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = NULL;
    const char *parallel_spec = NULL;
    const char *agent_goal = NULL;
    int shell_mode = 0;
    int max_tokens = 64;
    int n_threads = 4;
    float temp = 0.0f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--parallel") == 0 && i + 1 < argc) parallel_spec = argv[++i];
        else if (strcmp(argv[i], "--agent") == 0 && i + 1 < argc) agent_goal = argv[++i];
        else if (strcmp(argv[i], "--shell") == 0) shell_mode = 1;
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }

    Model m;
    if (model_load(&m, model_path) != 0) return 1;

    const char *arch =
#if defined(NLLM_USE_NEON)
        "ARM64 NEON SIMD";
#elif defined(NLLM_USE_AVX2)
        "x86-64 AVX2/FMA SIMD";
#else
        "Portable Scalar C11";
#endif
    printf("Loaded '%s' (%.2f MB) | dim=%d hidden=%d layers=%d heads=%d/%d vocab=%d | backend=%s\n",
           model_path, (double)m.mmap_size / (1024.0 * 1024.0),
           m.hdr.dim, m.hdr.hidden_dim, m.hdr.n_layers,
           m.hdr.n_heads, m.hdr.n_kv_heads, m.hdr.vocab_size, arch);

    if (parallel_spec) {
        char *copy = strdup(parallel_spec);
        char *prompts[16];
        int n_jobs = 0;
        char *tok = strtok(copy, "|");
        while (tok && n_jobs < 16) {
            prompts[n_jobs++] = tok;
            tok = strtok(NULL, "|");
        }
        run_parallel_batch(&m, prompts, n_jobs, n_threads, max_tokens, temp);
        free(copy);
    } else if (agent_goal) {
        run_agentic_mode(&m, agent_goal, n_threads, 3, max_tokens);
    } else if (shell_mode) {
        printf("\nNano-LLM Micro-OS Shell (commands: ask <text> | par <p1|p2> | agent <goal> | tool <cmd> | quit)\n");
        char line[1024];
        while (printf("nano-os> "), fflush(stdout), fgets(line, sizeof(line), stdin)) {
            size_t len = strlen(line);
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
            if (len == 0) continue;
            if (strcmp(line, "quit") == 0 || strcmp(line, "exit") == 0) break;
            if (strncmp(line, "par ", 4) == 0) {
                char *copy = strdup(line + 4);
                char *ps[16];
                int nj = 0;
                char *tk = strtok(copy, "|");
                while (tk && nj < 16) { ps[nj++] = tk; tk = strtok(NULL, "|"); }
                run_parallel_batch(&m, ps, nj, n_threads, max_tokens, temp);
                free(copy);
            } else if (strncmp(line, "agent ", 6) == 0) {
                run_agentic_mode(&m, line + 6, n_threads, 3, max_tokens);
            } else if (strncmp(line, "tool ", 5) == 0) {
                char obs[512];
                agent_exec_tool(&m, line + 5, obs, sizeof(obs));
                printf("[tool] %s\n", obs);
            } else {
                const char *p = (strncmp(line, "ask ", 4) == 0) ? (line + 4) : line;
                char out[2048];
                double tps = 0.0;
                int g = generate_text(&m, n_threads, p, max_tokens, temp, 42ULL, out, sizeof(out), &tps);
                printf("%s\n[generated %d tokens at %.1f tok/s]\n", out, g, tps);
            }
        }
    } else {
        const char *p = prompt ? prompt : "Hello";
        char out[2048];
        double tps = 0.0;
        int g = generate_text(&m, n_threads, p, max_tokens, temp, 42ULL, out, sizeof(out), &tps);
        printf("Prompt: %s\nOutput: %s\n[generated %d tokens at %.1f tok/s]\n", p, out, g, tps);
    }

    model_free(&m);
    return 0;
}
