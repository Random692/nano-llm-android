package com.nanollm.os

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.core.content.FileProvider
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.Executor

/**
 * Checks the repository's latest GitHub Release for a newer APK and installs it.
 *
 * CI publishes every push to main as a release tagged "build-<versionCode>" with the APK
 * attached, so comparing that number with BuildConfig.VERSION_CODE tells us if an update exists.
 */
object UpdateChecker {

    private const val LATEST_URL =
        "https://api.github.com/repos/${BuildConfig.UPDATE_REPO}/releases/latest"

    data class Release(val versionCode: Int, val name: String, val notes: String, val apkUrl: String)

    fun fetchLatest(): Release? {
        val conn = (URL(LATEST_URL).openConnection() as HttpURLConnection).apply {
            connectTimeout = 15000
            readTimeout = 15000
            setRequestProperty("Accept", "application/vnd.github+json")
        }
        try {
            if (conn.responseCode != 200) return null
            val json = JSONObject(conn.inputStream.bufferedReader().use { it.readText() })
            val tag = json.optString("tag_name")
            val code = tag.substringAfterLast('-').toIntOrNull() ?: return null
            val assets = json.optJSONArray("assets") ?: return null
            var apkUrl: String? = null
            for (i in 0 until assets.length()) {
                val a = assets.getJSONObject(i)
                if (a.optString("name").endsWith(".apk")) {
                    apkUrl = a.optString("browser_download_url"); break
                }
            }
            return Release(code, json.optString("name", tag), json.optString("body"), apkUrl ?: return null)
        } finally {
            conn.disconnect()
        }
    }

    /** Runs the check on [executor]; [silent] hides "no update" / error messages. */
    fun check(activity: Activity, executor: Executor, silent: Boolean, log: (String) -> Unit) {
        executor.execute {
            val release = try { fetchLatest() } catch (e: Exception) { null }
            activity.runOnUiThread {
                if (activity.isFinishing) return@runOnUiThread
                when {
                    release == null -> if (!silent) log("Update check nahi ho paya (internet ya release nahi mila).")
                    release.versionCode <= BuildConfig.VERSION_CODE ->
                        if (!silent) log("App up to date hai (build ${BuildConfig.VERSION_CODE}).")
                    else -> MaterialAlertDialogBuilder(activity)
                        .setTitle("Naya update: ${release.name}")
                        .setMessage("Aapke paas build ${BuildConfig.VERSION_CODE} hai, naya build ${release.versionCode} aa gaya hai.\n\n${release.notes.take(600)}")
                        .setPositiveButton("Download & install") { _, _ -> download(activity, executor, release, log) }
                        .setNegativeButton("Baad mein", null)
                        .show()
                }
            }
        }
    }

    private fun download(activity: Activity, executor: Executor, release: Release, log: (String) -> Unit) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
            !activity.packageManager.canRequestPackageInstalls()
        ) {
            log("Pehle 'Install unknown apps' permission allow karo, phir dobara 'Check for updates' dabao.")
            activity.startActivity(
                Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:${activity.packageName}"))
            )
            return
        }
        log("Update download ho raha hai...")
        executor.execute {
            try {
                val dir = File(activity.cacheDir, "updates").apply { mkdirs() }
                val out = File(dir, "update.apk")
                var url = release.apkUrl
                var conn: HttpURLConnection
                var hops = 0
                while (true) {
                    conn = (URL(url).openConnection() as HttpURLConnection).apply {
                        instanceFollowRedirects = false
                        connectTimeout = 20000
                        readTimeout = 60000
                    }
                    val code = conn.responseCode
                    if (code in 300..399 && hops++ < 5) {
                        url = conn.getHeaderField("Location"); conn.disconnect(); continue
                    }
                    if (code != 200) throw IllegalStateException("HTTP $code")
                    break
                }
                conn.inputStream.use { input -> FileOutputStream(out).use { input.copyTo(it) } }
                conn.disconnect()
                activity.runOnUiThread { install(activity, out) }
            } catch (e: Exception) {
                activity.runOnUiThread { log("Update download fail: ${e.message}") }
            }
        }
    }

    private fun install(activity: Activity, apk: File) {
        val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.fileprovider", apk)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        activity.startActivity(intent)
    }
}
