package com.nanollm.os

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.graphics.Typeface
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.inputmethod.EditorInfo
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.ChipGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.slider.Slider
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger

/**
 * MainActivity — chat-style UI for the Nano-LLM OS on-device engine.
 *
 *  - Modes: Ask (single prompt), Parallel (`p1 | p2 | p3`), Agent (ReAct tool loop)
 *  - Chat history saved on device, copy (long-press) and share
 *  - Settings for max tokens, temperature, threads
 *  - Model info, import your own .nllm, reset to the bundled demo model
 *  - Background Kaggle GPU retrain with hot-reload
 *  - Auto-update from the repository's GitHub Releases
 */
class MainActivity : AppCompatActivity() {

    private enum class Role { USER, BOT, SYSTEM }

    private lateinit var chatScroll: ScrollView
    private lateinit var chatContainer: LinearLayout
    private lateinit var inputBox: EditText
    private lateinit var toolbar: MaterialToolbar
    private lateinit var progress: LinearProgressIndicator
    private lateinit var modeGroup: ChipGroup
    private lateinit var prefs: SharedPreferences

    private val bgExecutor = Executors.newFixedThreadPool(2)
    private val busy = AtomicInteger(0)
    private lateinit var activeModelFile: File
    private var lastModelStatus = "Loading..."
    private val history = JSONArray()

    private val pickTrainingFile = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            val text = contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() } ?: ""
            if (text.isNotBlank()) startKaggleRetrain(text)
            else addMessage(Role.SYSTEM, "[ERR] Selected training file was empty.")
        }
    }

    private val pickModelFile = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) importModel(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        prefs = getSharedPreferences("nano_llm_prefs", Context.MODE_PRIVATE)

        toolbar = findViewById(R.id.toolbar)
        chatScroll = findViewById(R.id.chatScroll)
        chatContainer = findViewById(R.id.chatContainer)
        inputBox = findViewById(R.id.inputBox)
        progress = findViewById(R.id.progress)
        modeGroup = findViewById(R.id.modeGroup)

        toolbar.inflateMenu(R.menu.main_menu)
        toolbar.setOnMenuItemClickListener { item ->
            when (item.itemId) {
                R.id.menu_model -> showModelDialog()
                R.id.menu_settings -> showSettingsDialog()
                R.id.menu_kaggle -> showKaggleRetrainMenu()
                R.id.menu_share -> shareChat()
                R.id.menu_clear -> confirmClearChat()
                R.id.menu_update -> UpdateChecker.check(this, bgExecutor, silent = false) { addMessage(Role.SYSTEM, it) }
                R.id.menu_about -> showAbout()
            }
            true
        }
        toolbar.subtitle = "Model load ho raha hai..."

        modeGroup.setOnCheckedStateChangeListener { _, _ -> updateHint() }
        updateHint()

        findViewById<MaterialButton>(R.id.btnSend).setOnClickListener { send() }
        inputBox.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND) { send(); true } else false
        }

        restoreHistory()

        activeModelFile = File(File(filesDir, "models").apply { mkdirs() }, "active_model.nllm")
        if (!activeModelFile.exists()) copyBundledDemoModel(activeModelFile)
        val firstRun = history.length() == 0
        if (firstRun) addMessage(Role.SYSTEM, WELCOME, save = false)
        reloadModel(announce = firstRun)

        if (prefs.getBoolean("auto_update", true)) {
            UpdateChecker.check(this, bgExecutor, silent = true) { addMessage(Role.SYSTEM, it) }
        }
    }

    companion object {
        private const val WELCOME =
            "Namaste! Neeche message likho aur Send dabao.\n" +
                "• Ask: ek sawaal\n• Parallel: kai sawaal ek saath, | se alag karo\n• Agent: koi goal do, model tools use karega\n" +
                "Menu (⋮) mein: Settings, Model import, Kaggle train, Share, Updates.\n" +
                "Note: demo model bahut chhota hai (0.1 MB), jawab random lagenge. Kaggle train ya apna .nllm import karo."
    }

    override fun onDestroy() {
        super.onDestroy()
        bgExecutor.shutdown()
    }

    // ---------------------------------------------------------------- chat

    private fun currentMode(): Int = modeGroup.checkedChipId

    private fun updateHint() {
        inputBox.hint = when (currentMode()) {
            R.id.chipParallel -> "prompt1 | prompt2 | prompt3"
            R.id.chipAgent -> "Agent ka goal likho..."
            else -> "Message likho..."
        }
    }

    private fun send() {
        val text = inputBox.text.toString().trim()
        val tokens = prefs.getInt("max_tokens", 64)
        val threads = prefs.getInt("threads", 4)
        val temp = prefs.getFloat("temperature", 0.2f)
        when (currentMode()) {
            R.id.chipParallel -> {
                val spec = text.ifEmpty { "User: hello|User: status|User: parallel" }
                addMessage(Role.USER, "⇉ $spec")
                runTask { NativeEngine.nativeRunParallel(spec, tokens, maxOf(1, threads / 2)) }
            }
            R.id.chipAgent -> {
                val goal = text.ifEmpty { "Check sysinfo and calc:25*4+10" }
                addMessage(Role.USER, "🤖 $goal")
                runTask { NativeEngine.nativeRunAgent(goal, tokens, threads) }
            }
            else -> {
                if (text.isEmpty()) return
                addMessage(Role.USER, text)
                runTask { NativeEngine.nativeRunPrompt(text, tokens, threads, temp) }
            }
        }
        inputBox.setText("")
    }

    private fun runTask(work: () -> String) {
        setBusy(true)
        bgExecutor.execute {
            val res = try { work() } catch (e: Throwable) { "[ERR] ${e.message}" }
            runOnUiThread {
                setBusy(false)
                addMessage(Role.BOT, res)
            }
        }
    }

    private fun setBusy(on: Boolean) {
        val n = if (on) busy.incrementAndGet() else busy.decrementAndGet()
        progress.visibility = if (n > 0) View.VISIBLE else View.GONE
    }

    private fun addMessage(role: Role, text: String, save: Boolean = true) {
        val dp = resources.displayMetrics.density
        val bubble = TextView(this).apply {
            this.text = text
            textSize = if (role == Role.SYSTEM) 12f else 15f
            setTextIsSelectable(false)
            setPadding((14 * dp).toInt(), (10 * dp).toInt(), (14 * dp).toInt(), (10 * dp).toInt())
            when (role) {
                Role.USER -> {
                    setBackgroundResource(R.drawable.bubble_user)
                    setTextColor(ContextCompat.getColor(context, R.color.text))
                }
                Role.BOT -> {
                    setBackgroundResource(R.drawable.bubble_bot)
                    setTextColor(ContextCompat.getColor(context, R.color.green))
                    typeface = Typeface.MONOSPACE
                }
                Role.SYSTEM -> {
                    setBackgroundResource(R.drawable.bubble_system)
                    setTextColor(ContextCompat.getColor(context, R.color.text_dim))
                    typeface = Typeface.MONOSPACE
                }
            }
            setOnLongClickListener {
                copyToClipboard(text)
                true
            }
        }
        val lp = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            topMargin = (8 * dp).toInt()
            gravity = when (role) {
                Role.USER -> Gravity.END
                Role.BOT -> Gravity.START
                Role.SYSTEM -> Gravity.CENTER_HORIZONTAL
            }
            if (role == Role.USER) marginStart = (48 * dp).toInt() else marginEnd = (if (role == Role.BOT) 32 else 0).times(dp).toInt()
        }
        chatContainer.addView(bubble, lp)
        chatScroll.post { chatScroll.fullScroll(ScrollView.FOCUS_DOWN) }

        if (save) {
            history.put(JSONObject().put("r", role.name).put("t", text))
            while (history.length() > 300) history.remove(0)
            prefs.edit().putString("history", history.toString()).apply()
        }
    }

    private fun restoreHistory() {
        val saved = prefs.getString("history", null) ?: return
        try {
            val arr = JSONArray(saved)
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                val role = runCatching { Role.valueOf(o.getString("r")) }.getOrDefault(Role.SYSTEM)
                history.put(o)
                addMessage(role, o.getString("t"), save = false)
            }
        } catch (_: Exception) { /* ignore corrupt history */ }
    }

    private fun confirmClearChat() {
        MaterialAlertDialogBuilder(this)
            .setTitle("Chat clear karein?")
            .setMessage("Saari purani baatein is phone se hata di jayengi.")
            .setPositiveButton("Clear") { _, _ ->
                chatContainer.removeAllViews()
                while (history.length() > 0) history.remove(0)
                prefs.edit().remove("history").apply()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun chatAsText(): String = buildString {
        for (i in 0 until history.length()) {
            val o = history.getJSONObject(i)
            val who = when (o.optString("r")) { "USER" -> "You"; "BOT" -> "Nano-LLM"; else -> "System" }
            append(who).append(": ").append(o.optString("t")).append("\n\n")
        }
    }

    private fun shareChat() {
        val text = chatAsText()
        if (text.isBlank()) { toast("Chat khaali hai"); return }
        startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_TEXT, text)
        }, "Share chat"))
    }

    private fun copyToClipboard(text: String) {
        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        cm.setPrimaryClip(ClipData.newPlainText("Nano-LLM", text))
        toast("Copy ho gaya")
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    // ---------------------------------------------------------------- model

    private fun reloadModel(announce: Boolean) {
        setBusy(true)
        bgExecutor.execute {
            val status = NativeEngine.nativeLoadModel(activeModelFile.absolutePath)
            runOnUiThread {
                setBusy(false)
                lastModelStatus = status
                toolbar.subtitle = if (status.startsWith("OK"))
                    "Ready • %.1f MB".format(activeModelFile.length() / (1024.0 * 1024.0))
                else "Model load fail"
                if (announce || !status.startsWith("OK")) addMessage(Role.SYSTEM, status)
            }
        }
    }

    private fun showModelDialog() {
        val sizeMb = activeModelFile.length() / (1024.0 * 1024.0)
        MaterialAlertDialogBuilder(this)
            .setTitle("Model info")
            .setMessage(
                "File: ${activeModelFile.name}\nSize: ${"%.2f".format(sizeMb)} MB\n\n$lastModelStatus\n\n" +
                    "Apna .nllm model (≤ 50 MB) import kar sakte ho ya demo model wapas la sakte ho."
            )
            .setPositiveButton("Import .nllm") { _, _ -> pickModelFile.launch("*/*") }
            .setNeutralButton("Reset demo") { _, _ ->
                copyBundledDemoModel(activeModelFile)
                addMessage(Role.SYSTEM, "Demo model wapas lagaya gaya.")
                reloadModel(announce = true)
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun importModel(uri: Uri) {
        setBusy(true)
        bgExecutor.execute {
            val msg = try {
                val tmp = File(activeModelFile.parentFile, "import.tmp")
                contentResolver.openInputStream(uri)?.use { input ->
                    FileOutputStream(tmp).use { input.copyTo(it) }
                } ?: throw IllegalStateException("File khul nahi payi")
                val magic = tmp.inputStream().use { s -> ByteArray(4).also { s.read(it) } }
                when {
                    String(magic, Charsets.US_ASCII) != "NLLM" -> { tmp.delete(); "[ERR] Ye .nllm model file nahi hai." }
                    tmp.length() > 50L * 1024 * 1024 -> { tmp.delete(); "[ERR] Model 50 MB se bada hai." }
                    else -> {
                        if (!tmp.renameTo(activeModelFile)) {
                            tmp.copyTo(activeModelFile, overwrite = true); tmp.delete()
                        }
                        null
                    }
                }
            } catch (e: Exception) {
                "[ERR] Import fail: ${e.message}"
            }
            runOnUiThread {
                setBusy(false)
                if (msg != null) addMessage(Role.SYSTEM, msg)
                else {
                    addMessage(Role.SYSTEM, "Naya model import hua, load ho raha hai...")
                    reloadModel(announce = true)
                }
            }
        }
    }

    private fun copyBundledDemoModel(dest: File) {
        assets.open("starter_demo.nllm").use { input ->
            FileOutputStream(dest).use { output -> input.copyTo(output) }
        }
    }

    // ---------------------------------------------------------------- settings

    private fun showSettingsDialog() {
        val view = layoutInflater.inflate(R.layout.dialog_settings, null)
        val lblTokens = view.findViewById<TextView>(R.id.lblTokens)
        val lblTemp = view.findViewById<TextView>(R.id.lblTemp)
        val lblThreads = view.findViewById<TextView>(R.id.lblThreads)
        val sTokens = view.findViewById<Slider>(R.id.sliderTokens)
        val sTemp = view.findViewById<Slider>(R.id.sliderTemp)
        val sThreads = view.findViewById<Slider>(R.id.sliderThreads)
        val swUpdate = view.findViewById<MaterialSwitch>(R.id.switchAutoUpdate)

        sTokens.value = prefs.getInt("max_tokens", 64).coerceIn(16, 256).let { (it / 16) * 16 }.toFloat()
        sTemp.value = (Math.round(prefs.getFloat("temperature", 0.2f).coerceIn(0f, 1.5f) * 10) / 10f)
        sThreads.value = prefs.getInt("threads", 4).coerceIn(1, 8).toFloat()
        swUpdate.isChecked = prefs.getBoolean("auto_update", true)

        fun refresh() {
            lblTokens.text = "Max tokens: ${sTokens.value.toInt()}"
            lblTemp.text = "Temperature: ${"%.1f".format(sTemp.value)}"
            lblThreads.text = "CPU threads: ${sThreads.value.toInt()}"
        }
        refresh()
        sTokens.addOnChangeListener { _, _, _ -> refresh() }
        sTemp.addOnChangeListener { _, _, _ -> refresh() }
        sThreads.addOnChangeListener { _, _, _ -> refresh() }

        MaterialAlertDialogBuilder(this)
            .setTitle("Settings")
            .setView(view)
            .setPositiveButton("Save") { _, _ ->
                prefs.edit()
                    .putInt("max_tokens", sTokens.value.toInt())
                    .putFloat("temperature", sTemp.value)
                    .putInt("threads", sThreads.value.toInt())
                    .putBoolean("auto_update", swUpdate.isChecked)
                    .apply()
                toast("Settings save ho gayi")
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showAbout() {
        MaterialAlertDialogBuilder(this)
            .setTitle("Nano-LLM OS")
            .setMessage(
                "Version ${BuildConfig.VERSION_NAME} (build ${BuildConfig.VERSION_CODE})\n\n" +
                    "On-device ARM64 NEON LLM engine.\nUpdates: github.com/${BuildConfig.UPDATE_REPO}/releases"
            )
            .setPositiveButton("OK", null)
            .show()
    }

    // ---------------------------------------------------------------- kaggle

    private fun showKaggleRetrainMenu() {
        val savedUser = prefs.getString("kaggle_user", "") ?: ""
        val savedKey = prefs.getString("kaggle_key", "") ?: ""

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 24, 48, 8)
        }
        val userField = EditText(this).apply {
            hint = "Kaggle Username"
            setText(savedUser)
        }
        val keyField = EditText(this).apply {
            hint = "Kaggle API Key (from kaggle.json)"
            setText(savedKey)
        }
        layout.addView(userField)
        layout.addView(keyField)

        fun saveCreds() = prefs.edit()
            .putString("kaggle_user", userField.text.toString().trim())
            .putString("kaggle_key", keyField.text.toString().trim())
            .apply()

        MaterialAlertDialogBuilder(this)
            .setTitle("Kaggle Background Auto-Retrain")
            .setMessage(
                "Kaggle ke GPU pe aapke text se naya model train hoga aur app ka model apne aap badal jayega.\n\n" +
                    "1. kaggle.com > Settings > API > Create New Token se username aur key lo.\n" +
                    "2. Training data do: ek .txt file chuno, YA neeche message box mein kam se kam 128 characters likh ke 'Input box text' dabao.\n\n" +
                    "Abhi input box mein ${inputBox.text.length} characters hain."
            )
            .setView(layout)
            .setPositiveButton(".txt file chuno") { _, _ ->
                saveCreds()
                pickTrainingFile.launch("text/*")
            }
            .setNeutralButton("Input box text") { _, _ ->
                saveCreds()
                val txt = inputBox.text.toString()
                if (txt.trim().length < 128) {
                    addMessage(Role.SYSTEM, "Training ke liye message box mein kam se kam 128 characters chahiye (abhi ${txt.trim().length} hain). Ya .txt file chuno.")
                } else startKaggleRetrain(txt)
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun startKaggleRetrain(trainingText: String) {
        val user = prefs.getString("kaggle_user", "") ?: ""
        val key = prefs.getString("kaggle_key", "") ?: ""

        addMessage(Role.SYSTEM, "=== Starting Background Kaggle GPU Retrain ===")
        setBusy(true)
        bgExecutor.execute {
            val trainer = KaggleTrainer(user, key)
            trainer.trainAndReplaceModel(
                trainingText = trainingText,
                steps = 400,
                activeModelFile = activeModelFile,
                onProgress = { msg -> runOnUiThread { addMessage(Role.SYSTEM, msg) } },
                onModelReplaced = { _, sizeMb ->
                    runOnUiThread {
                        setBusy(false)
                        addMessage(Role.SYSTEM, "[SUCCESS] Model replaced (${"%.2f".format(sizeMb)} MB) & hot-reloaded!")
                        reloadModel(announce = true)
                    }
                },
                onError = { err -> runOnUiThread { setBusy(false); addMessage(Role.SYSTEM, "[ERR] $err") } }
            )
        }
    }
}
