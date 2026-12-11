package com.nanollm.os

import android.util.Base64
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.zip.GZIPOutputStream

/**
 * KaggleTrainer — Background Kaggle REST API client for auto-retraining <= 50 MB .nllm models.
 *
 * Flow:
 *  1. Gzip + Base64 packs the user's training text into a self-contained PyTorch GPU kernel
 *     that trains a <= 50 MB Q8_0 Transformer and writes /kaggle/working/nano_50mb.nllm.
 *  2. Pushes & launches the private GPU kernel via POST https://www.kaggle.com/api/v1/kernels/push
 *  3. Polls GET https://www.kaggle.com/api/v1/kernels/status until status == "complete"
 *  4. Fetches output file URL from GET https://www.kaggle.com/api/v1/kernels/output
 *  5. Downloads nano_50mb.nllm, validates NLLM magic header & <= 50 MB budget,
 *     atomically replaces activeModelFile, and invokes onModelReplaced() to hot-reload JNI.
 */
class KaggleTrainer(
    private val username: String,
    private val apiKey: String,
    private val kernelSlug: String = "nano-llm-50mb-trainer"
) {
    // New Kaggle API tokens ("KGAT_...") use Bearer auth; legacy kaggle.json keys use Basic auth.
    private val authHeader: String =
        if (apiKey.startsWith("KGAT_")) "Bearer $apiKey"
        else "Basic " + Base64.encodeToString("$username:$apiKey".toByteArray(Charsets.UTF_8), Base64.NO_WRAP)

    fun trainAndReplaceModel(
        trainingText: String,
        steps: Int,
        activeModelFile: File,
        onProgress: (String) -> Unit,
        onModelReplaced: (File, Double) -> Unit,
        onError: (String) -> Unit
    ) {
        try {
            if (username.isBlank() || apiKey.isBlank()) {
                onError("Missing Kaggle username or API key.")
                return
            }
            if (trainingText.length < 128) {
                onError("Please provide at least 128 characters of training text.")
                return
            }

            onProgress("[Kaggle] Compressing training data (${trainingText.length} chars)...")
            val compressedB64 = gzipBase64(trainingText)
            val scriptSource = buildKaggleTrainingScript(compressedB64, steps)

            onProgress("[Kaggle] Pushing GPU kernel '$username/$kernelSlug'...")
            val payload = JSONObject().apply {
                put("slug", "$username/$kernelSlug")
                put("newTitle", "Nano LLM 50MB Trainer")
                put("text", scriptSource)
                put("language", "python")
                put("kernelType", "script")
                put("isPrivate", true)
                put("enableGpu", true)
                put("enableInternet", false)
            }
            val pushResp = httpRequest(
                url = "https://www.kaggle.com/api/v1/kernels/push",
                method = "POST",
                body = payload.toString()
            )
            onProgress("[Kaggle] Kernel triggered. Waiting for Kaggle GPU server...")

            // Poll kernel execution status every 15s (up to 60 min)
            var completed = false
            for (attempt in 1..240) {
                Thread.sleep(15_000L)
                val statusJson = fetchKernelStatus()
                val status = statusJson.optString("status", "unknown").lowercase()
                val failureMsg = statusJson.optString("failureMessage", "")
                onProgress("[Kaggle] Status ($attempt): $status ${if (failureMsg.isNotEmpty()) "- $failureMsg" else ""}")

                if (status == "complete") {
                    completed = true
                    break
                } else if (status == "error" || status == "cancelacknowledged" || status == "cancelled") {
                    onError("Kaggle kernel failed ($status): $failureMsg")
                    return
                }
            }

            if (!completed) {
                onError("Timed out waiting for Kaggle training kernel to finish.")
                return
            }

            onProgress("[Kaggle] Training complete! Fetching trained nano_50mb.nllm URL...")
            val downloadUrl = findModelOutputUrl()
            if (downloadUrl == null) {
                onError("Could not find nano_50mb.nllm in Kaggle kernel outputs (pushResp=$pushResp).")
                return
            }

            onProgress("[Kaggle] Downloading newly trained model to Android storage...")
            activeModelFile.parentFile?.mkdirs()
            val tmpFile = File(activeModelFile.parentFile, "active_model.nllm.tmp")
            downloadFile(downloadUrl, tmpFile)

            // Verify NLLM magic header (0x4D4C4C4E -> 'N','L','L','M') and <= 50 MB cap
            val sizeMb = tmpFile.length().toDouble() / (1024.0 * 1024.0)
            if (tmpFile.length() < 64 || sizeMb > 50.0) {
                tmpFile.delete()
                onError("Downloaded file failed validation (size=${"%.2f".format(sizeMb)} MB).")
                return
            }
            val magic = tmpFile.inputStream().use { ins ->
                val b = ByteArray(4)
                ins.read(b)
                String(b, Charsets.US_ASCII)
            }
            if (magic != "NLLM") {
                tmpFile.delete()
                onError("Downloaded file is not a valid .nllm binary (header='$magic').")
                return
            }

            // Atomic swap over active model
            if (activeModelFile.exists()) activeModelFile.delete()
            if (!tmpFile.renameTo(activeModelFile)) {
                tmpFile.copyTo(activeModelFile, overwrite = true)
                tmpFile.delete()
            }

            onProgress("[Kaggle] Replaced active model (${"%.2f".format(sizeMb)} MB). Hot-reloading engine...")
            onModelReplaced(activeModelFile, sizeMb)
        } catch (e: Exception) {
            onError("Kaggle auto-retrain error: ${e.message ?: e.javaClass.simpleName}")
        }
    }

    private fun fetchKernelStatus(): JSONObject {
        val u = URLEncoder.encode(username, "UTF-8")
        val s = URLEncoder.encode(kernelSlug, "UTF-8")
        return try {
            JSONObject(httpRequest("https://www.kaggle.com/api/v1/kernels/status?userName=$u&kernelSlug=$s", "GET"))
        } catch (_: Exception) {
            JSONObject(httpRequest("https://www.kaggle.com/api/v1/kernels/status/$u/$s", "GET"))
        }
    }

    private fun findModelOutputUrl(): String? {
        val u = URLEncoder.encode(username, "UTF-8")
        val s = URLEncoder.encode(kernelSlug, "UTF-8")
        val raw = try {
            httpRequest("https://www.kaggle.com/api/v1/kernels/output?userName=$u&kernelSlug=$s", "GET")
        } catch (_: Exception) {
            httpRequest("https://www.kaggle.com/api/v1/kernels/output/$u/$s", "GET")
        }
        val json = JSONObject(raw)
        val files: JSONArray = json.optJSONArray("files") ?: return null
        for (i in 0 until files.length()) {
            val f = files.getJSONObject(i)
            val name = f.optString("fileName", "")
            if (name.endsWith(".nllm")) {
                return f.optString("url", null)
            }
        }
        return null
    }

    /**
     * Checks that the username + API key are accepted by Kaggle.
     * Returns (true, message) when connected, (false, reason) otherwise. Call off the UI thread.
     */
    fun testConnection(): Pair<Boolean, String> {
        if (username.isBlank() || apiKey.isBlank()) return false to "Username aur API key dono bharo."
        return try {
            val conn = (URL("https://www.kaggle.com/api/v1/kernels/list?mine=true&pageSize=1")
                .openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 20_000
                setRequestProperty("Authorization", authHeader)
                setRequestProperty("Accept", "application/json")
            }
            val code = conn.responseCode
            conn.disconnect()
            when (code) {
                in 200..299 -> true to "Connected ✓ ($username)"
                401, 403 -> false to "Username ya API key galat hai (HTTP $code). Kaggle Settings > API se naya token ya Legacy API key try karo."
                else -> false to "Kaggle ne HTTP $code diya, baad mein try karo."
            }
        } catch (e: Exception) {
            false to "Internet/Kaggle tak nahi pahunch paya: ${e.message}"
        }
    }

    private fun httpRequest(url: String, method: String, body: String? = null): String {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = 30_000
            readTimeout = 60_000
            setRequestProperty("Authorization", authHeader)
            setRequestProperty("Accept", "application/json")
            if (body != null) {
                doOutput = true
                setRequestProperty("Content-Type", "application/json")
            }
        }
        if (body != null) {
            conn.outputStream.use { it.write(body.toByteArray(Charsets.UTF_8)) }
        }
        val code = conn.responseCode
        val stream = if (code in 200..299) conn.inputStream else conn.errorStream
        val text = stream?.bufferedReader()?.use { it.readText() } ?: ""
        conn.disconnect()
        if (code !in 200..299) {
            throw RuntimeException("HTTP $code from $url: $text")
        }
        return text
    }

    private fun downloadFile(url: String, dest: File) {
        val conn = (URL(url).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 30_000
            readTimeout = 180_000
            instanceFollowRedirects = true
            if (url.contains("kaggle.com")) {
                setRequestProperty("Authorization", authHeader)
            }
        }
        val code = conn.responseCode
        if (code !in 200..299) {
            conn.disconnect()
            throw RuntimeException("Download failed with HTTP $code")
        }
        conn.inputStream.use { input ->
            FileOutputStream(dest).use { output ->
                input.copyTo(output)
            }
        }
        conn.disconnect()
    }

    private fun gzipBase64(text: String): String {
        val bos = ByteArrayOutputStream()
        GZIPOutputStream(bos).use { it.write(text.toByteArray(Charsets.UTF_8)) }
        return Base64.encodeToString(bos.toByteArray(), Base64.NO_WRAP)
    }

    private fun buildKaggleTrainingScript(compressedB64: String, steps: Int): String = """
import base64, gzip, math, os, struct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_B64 = "$compressedB64"
raw_bytes = gzip.decompress(base64.b64decode(DATA_B64))
while len(raw_bytes) < 4096:
    raw_bytes = raw_bytes + b"\n" + raw_bytes

data = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.int64))
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Kaggle GPU device:", device, "| bytes:", len(data))

# Calibrated <= 50 MB Q8_0 architecture (dim=512, hidden=1408, layers=12 -> ~40.3 MB)
# For small personal corpora (< 50 KB), auto-scales to a fast 6L/256d model (~5.5 MB) to converge quickly.
if len(raw_bytes) < 50_000:
    cfg = dict(dim=256, hidden_dim=704, n_layers=6, n_heads=8, n_kv_heads=4, vocab_size=256, seq_len=256, shared_cls=1, rope_theta=10000.0, rms_eps=1e-5)
else:
    cfg = dict(dim=512, hidden_dim=1408, n_layers=12, n_heads=8, n_kv_heads=4, vocab_size=256, seq_len=512, shared_cls=1, rope_theta=10000.0, rms_eps=1e-5)

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def rope(x, theta=10000.0):
    B, T, H, D = x.shape
    freqs = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device).float() / D))
    angles = torch.outer(torch.arange(T, device=x.device).float(), freqs)
    c, s = torch.cos(angles)[None, :, None, :], torch.sin(angles)[None, :, None, :]
    out = torch.empty_like(x)
    out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
    out[..., 1::2] = x[..., 0::2] * s + x[..., 1::2] * c
    return out

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.nh, self.nkv = c["n_heads"], c["n_kv_heads"]
        self.hd = c["dim"] // self.nh
        kv = self.hd * self.nkv
        self.rms_att = RMSNorm(c["dim"], c["rms_eps"])
        self.wq = nn.Linear(c["dim"], c["dim"], bias=False)
        self.wk = nn.Linear(c["dim"], kv, bias=False)
        self.wv = nn.Linear(c["dim"], kv, bias=False)
        self.wo = nn.Linear(c["dim"], c["dim"], bias=False)
        self.rms_ffn = RMSNorm(c["dim"], c["rms_eps"])
        self.w1 = nn.Linear(c["dim"], c["hidden_dim"], bias=False)
        self.w2 = nn.Linear(c["hidden_dim"], c["dim"], bias=False)
        self.w3 = nn.Linear(c["dim"], c["hidden_dim"], bias=False)
    def forward(self, x):
        B, T, D = x.shape
        h = self.rms_att(x)
        q = rope(self.wq(h).view(B, T, self.nh, self.hd))
        k = rope(self.wk(h).view(B, T, self.nkv, self.hd)).repeat_interleave(self.nh // self.nkv, dim=2)
        v = self.wv(h).view(B, T, self.nkv, self.hd).repeat_interleave(self.nh // self.nkv, dim=2)
        a = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2), is_causal=True)
        x = x + self.wo(a.transpose(1,2).contiguous().view(B, T, D))
        h2 = self.rms_ffn(x)
        return x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))

class NanoModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.emb = nn.Embedding(c["vocab_size"], c["dim"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["n_layers"])])
        self.rms_final = RMSNorm(c["dim"], c["rms_eps"])
    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for blk in self.layers:
            x = blk(x)
        logits = F.linear(self.rms_final(x), self.emb.weight)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

model = NanoModel(cfg).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.05)
seq = min(128, len(data) - 2)
steps = $steps
for step in range(1, steps + 1):
    ix = torch.randint(0, len(data) - seq - 1, (16,))
    xb = torch.stack([data[i:i+seq] for i in ix]).to(device)
    yb = torch.stack([data[i+1:i+seq+1] for i in ix]).to(device)
    opt.zero_grad(set_to_none=True)
    _, loss = model(xb, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
        print(f"step {step}/{steps} loss={loss.item():.4f}")

def q8(mat):
    m = np.ascontiguousarray(mat.detach().cpu().float().numpy())
    rows, cols = m.shape
    blocks = m.reshape(rows * (cols // 32), 32)
    ma = np.max(np.abs(blocks), axis=1)
    sc = np.where(ma > 0, ma / 127.0, 1.0).astype(np.float32)
    inv = np.where(ma > 0, 127.0 / ma, 0.0).astype(np.float32)
    qs = np.clip(np.round(blocks * inv[:, None]), -127, 127).astype(np.int8)
    dt = np.dtype([("scale", "<f4"), ("qs", "i1", (32,))])
    pk = np.empty(rows * (cols // 32), dtype=dt)
    pk["scale"], pk["qs"] = sc, qs
    return pk.tobytes()

out_path = "/kaggle/working/nano_50mb.nllm"
with open(out_path, "wb") as f:
    f.write(struct.pack("<IIiiiiiiiiff4I", 0x4D4C4C4E, 1, cfg["dim"], cfg["hidden_dim"], cfg["n_layers"], cfg["n_heads"], cfg["n_kv_heads"], cfg["vocab_size"], cfg["seq_len"], 1, 10000.0, 1e-5, 0, 0, 0, 0))
    f.write(q8(model.emb.weight))
    for blk in model.layers:
        f.write(np.ascontiguousarray(blk.rms_att.weight.detach().cpu().float().numpy(), dtype="<f4").tobytes())
        for w in (blk.wq.weight, blk.wk.weight, blk.wv.weight, blk.wo.weight):
            f.write(q8(w))
        f.write(np.ascontiguousarray(blk.rms_ffn.weight.detach().cpu().float().numpy(), dtype="<f4").tobytes())
        for w in (blk.w1.weight, blk.w2.weight, blk.w3.weight):
            f.write(q8(w))
    f.write(np.ascontiguousarray(model.rms_final.weight.detach().cpu().float().numpy(), dtype="<f4").tobytes())
    for i in range(256):
        f.write(struct.pack("<H", 1) + bytes([i]))
print("Saved", out_path, round(os.path.getsize(out_path) / (1024*1024), 2), "MB")
""".trimIndent()
}
