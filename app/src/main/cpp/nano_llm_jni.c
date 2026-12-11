/*
 * nano_llm_jni.c — Android JNI Bridge for Nano-LLM Parallel Micro-OS Engine
 *
 * Wraps the zero-dependency ARM64 NEON Q8_0 inference engine directly inside
 * an Android APK (no Termux required). Exposes:
 *   - nativeLoadModel(path)       : zero-copy mmap() load / hot-swap after Kaggle retrain
 *   - nativeRunPrompt(p, n, t)    : single-stream inference
 *   - nativeRunParallel(spec,n,t) : concurrent multi-worker execution on shared mmap weights
 *   - nativeRunAgent(goal, n, t)  : Agentic Mode ReAct tool loop
 *   - nativeModelInfo()           : current model stats & SIMD backend
 */

#include <jni.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Include the core engine without its CLI main() */
#define main nano_llm_cli_main_unused
#include "nano_llm_os.c"
#undef main

static Model           g_model;
static int             g_loaded = 0;
static pthread_mutex_t g_model_mu = PTHREAD_MUTEX_INITIALIZER;

JNIEXPORT jstring JNICALL
Java_com_nanollm_os_NativeEngine_nativeLoadModel(JNIEnv *env, jobject thiz, jstring jpath) {
    (void)thiz;
    const char *path = (*env)->GetStringUTFChars(env, jpath, NULL);
    if (!path) return (*env)->NewStringUTF(env, "Error: null path");

    pthread_mutex_lock(&g_model_mu);
    if (g_loaded) {
        model_free(&g_model);
        g_loaded = 0;
    }
    int rc = model_load(&g_model, path);
    char msg[512];
    if (rc == 0) {
        g_loaded = 1;
        const char *arch =
#if defined(NLLM_USE_NEON)
            "ARM64 NEON SIMD";
#elif defined(NLLM_USE_AVX2)
            "x86-64 AVX2/FMA SIMD";
#else
            "Portable Scalar C11";
#endif
        snprintf(msg, sizeof(msg),
                 "OK | Loaded %.2f MB | dim=%d hidden=%d layers=%d heads=%d/%d | %s",
                 (double)g_model.mmap_size / (1024.0 * 1024.0),
                 g_model.hdr.dim, g_model.hdr.hidden_dim, g_model.hdr.n_layers,
                 g_model.hdr.n_heads, g_model.hdr.n_kv_heads, arch);
    } else {
        snprintf(msg, sizeof(msg), "ERR | Failed to load .nllm model from %s", path);
    }
    pthread_mutex_unlock(&g_model_mu);

    (*env)->ReleaseStringUTFChars(env, jpath, path);
    return (*env)->NewStringUTF(env, msg);
}

JNIEXPORT jstring JNICALL
Java_com_nanollm_os_NativeEngine_nativeRunPrompt(
    JNIEnv *env, jobject thiz, jstring jprompt, jint max_tokens, jint n_threads, jfloat temp
) {
    (void)thiz;
    const char *prompt = (*env)->GetStringUTFChars(env, jprompt, NULL);
    char out[4096];
    char resp[4608];

    pthread_mutex_lock(&g_model_mu);
    if (!g_loaded) {
        pthread_mutex_unlock(&g_model_mu);
        (*env)->ReleaseStringUTFChars(env, jprompt, prompt);
        return (*env)->NewStringUTF(env, "Error: no .nllm model loaded.");
    }
    double tps = 0.0;
    int g = generate_text(&g_model, n_threads, prompt, max_tokens, temp, 42ULL, out, sizeof(out), &tps);
    pthread_mutex_unlock(&g_model_mu);

    snprintf(resp, sizeof(resp), "%s\n\n[generated %d tokens @ %.1f tok/s]", out, g, tps);
    (*env)->ReleaseStringUTFChars(env, jprompt, prompt);
    return (*env)->NewStringUTF(env, resp);
}

JNIEXPORT jstring JNICALL
Java_com_nanollm_os_NativeEngine_nativeRunParallel(
    JNIEnv *env, jobject thiz, jstring jspec, jint max_tokens, jint threads_per_worker
) {
    (void)thiz;
    const char *spec = (*env)->GetStringUTFChars(env, jspec, NULL);
    pthread_mutex_lock(&g_model_mu);
    if (!g_loaded) {
        pthread_mutex_unlock(&g_model_mu);
        (*env)->ReleaseStringUTFChars(env, jspec, spec);
        return (*env)->NewStringUTF(env, "Error: no .nllm model loaded.");
    }

    char *copy = strdup(spec);
    char *prompts[8];
    int n_jobs = 0;
    char *tok = strtok(copy, "|");
    while (tok && n_jobs < 8) {
        prompts[n_jobs++] = tok;
        tok = strtok(NULL, "|");
    }

    ParallelJob *jobs = (ParallelJob *)calloc((size_t)n_jobs, sizeof(ParallelJob));
    pthread_t   *tids = (pthread_t *)calloc((size_t)n_jobs, sizeof(pthread_t));
    double t0 = now_sec();
    for (int i = 0; i < n_jobs; i++) {
        jobs[i].worker_id = i + 1;
        jobs[i].model = &g_model;
        jobs[i].threads_per_worker = threads_per_worker;
        jobs[i].prompt = prompts[i];
        jobs[i].max_tokens = max_tokens;
        jobs[i].temp = 0.2f;
        jobs[i].seed = 1337ULL + (uint64_t)i * 7919ULL;
        pthread_create(&tids[i], NULL, parallel_worker_entry, &jobs[i]);
    }
    for (int i = 0; i < n_jobs; i++) pthread_join(tids[i], NULL);
    double elapsed = now_sec() - t0;
    pthread_mutex_unlock(&g_model_mu);

    size_t cap = 16384;
    char *buf = (char *)calloc(1, cap);
    int total_toks = 0;
    size_t off = (size_t)snprintf(buf, cap, "=== Parallel Workers (%d active, %.3fs) ===\n", n_jobs, elapsed);
    for (int i = 0; i < n_jobs && off + 256 < cap; i++) {
        total_toks += jobs[i].generated_tokens;
        off += (size_t)snprintf(buf + off, cap - off,
                                "[Worker #%d | %.1f tok/s] %s\n  -> %s\n",
                                jobs[i].worker_id, jobs[i].tok_per_sec,
                                jobs[i].prompt, jobs[i].output);
    }
    if (elapsed > 0.0 && off + 128 < cap) {
        snprintf(buf + off, cap - off, "Aggregate: %.1f tok/s across %d workers",
                 (double)total_toks / elapsed, n_jobs);
    }

    free(jobs);
    free(tids);
    free(copy);
    (*env)->ReleaseStringUTFChars(env, jspec, spec);

    jstring res = (*env)->NewStringUTF(env, buf);
    free(buf);
    return res;
}

JNIEXPORT jstring JNICALL
Java_com_nanollm_os_NativeEngine_nativeRunAgent(
    JNIEnv *env, jobject thiz, jstring jgoal, jint max_tokens, jint n_threads
) {
    (void)thiz;
    const char *goal = (*env)->GetStringUTFChars(env, jgoal, NULL);
    pthread_mutex_lock(&g_model_mu);
    if (!g_loaded) {
        pthread_mutex_unlock(&g_model_mu);
        (*env)->ReleaseStringUTFChars(env, jgoal, goal);
        return (*env)->NewStringUTF(env, "Error: no .nllm model loaded.");
    }

    char out[8192];
    size_t off = (size_t)snprintf(out, sizeof(out), "=== Agentic Mode ===\nGoal: %s\n", goal);
    char scratchpad[4096];
    snprintf(scratchpad, sizeof(scratchpad), "Goal: %s\n", goal);

    char obs[512];
    if (strstr(goal, "sysinfo") || strstr(goal, "size") || strstr(goal, "core") || strstr(goal, "memory")) {
        agent_exec_tool(&g_model, "sysinfo", obs, sizeof(obs));
        off += (size_t)snprintf(out + off, sizeof(out) - off, "[Tool: sysinfo] %s\n", obs);
        strncat(scratchpad, "Observation: ", sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, obs, sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, "\n", sizeof(scratchpad) - strlen(scratchpad) - 1);
    }
    const char *calc_pos = strstr(goal, "calc:");
    if (calc_pos) {
        agent_exec_tool(&g_model, calc_pos, obs, sizeof(obs));
        off += (size_t)snprintf(out + off, sizeof(out) - off, "[Tool: %s] %s\n", calc_pos, obs);
        strncat(scratchpad, "Observation: ", sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, obs, sizeof(scratchpad) - strlen(scratchpad) - 1);
        strncat(scratchpad, "\n", sizeof(scratchpad) - strlen(scratchpad) - 1);
    }
    if (strstr(goal, "time")) {
        agent_exec_tool(&g_model, "time", obs, sizeof(obs));
        off += (size_t)snprintf(out + off, sizeof(out) - off, "[Tool: time] %s\n", obs);
    }

    char gen[1024];
    double tps = 0.0;
    generate_text(&g_model, n_threads, scratchpad, max_tokens, 0.2f, 99ULL, gen, sizeof(gen), &tps);
    snprintf(out + off, sizeof(out) - off, "[Agent Output @ %.1f tok/s]\n%s", tps, gen);
    pthread_mutex_unlock(&g_model_mu);

    (*env)->ReleaseStringUTFChars(env, jgoal, goal);
    return (*env)->NewStringUTF(env, out);
}
