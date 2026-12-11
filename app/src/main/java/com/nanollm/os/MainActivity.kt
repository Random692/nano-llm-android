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
import android.view.ViewGroup
import android.widget.ArrayAdapter
import android.widget.EditText
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.ListView
import android.widget.PopupMenu
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.GravityCompat
import androidx.drawerlayout.widget.DrawerLayout
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.Chip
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
 * MainActivity — clean chat UI for the Nano-LLM OS on-device engine.
 *
 *  - Side drawer: new chat, saved chats (tap to open, long-press to delete), tools
 *  - Modes: Ask (single prompt), Parallel (`p1 | p2 | p3`), Agent (ReAct tool loop)
 *  - Long-press a message to copy it, share a whole chat
 *  - Settings for max tokens, temperature, threads, auto-update
 *  - Model info, import your own .nllm, reset to the bundled demo model
 *  - Kaggle GPU retrain with "Test connection" and a live status banner
 *  - Auto-update from the repository's GitHub Releases
 */
class MainActivity : AppCompatActivity() {

    private enum class Role { USER, BOT, SYSTEM }
    private enum class Mode(val label: String) { ASK("Ask"), PARALLEL("Parallel"), AGENT("Agent") }

    private lateinit var drawer: DrawerLayout
    private lateinit var toolbar: MaterialToolbar
    private lateinit var progress: LinearProgressIndicator
    private lateinit var kaggleBanner: TextView
    private lateinit var chatScroll: ScrollView
    private lateinit var chatContainer: LinearLayout
    private lateinit var emptyState: View
    private lateinit var inputBox: EditText
    private lateinit var btnMode: MaterialButton
    private lateinit var chatList: ListView
    private lateinit var prefs: SharedPreferences

    private val bgExecutor = Executors.newFixedThreadPool(3)
    private val busy = AtomicInteger(0)
    private lateinit var activeModelFile: File
    private var lastModelStatus = "Loading..."
    private var mode = Mode.ASK

    /** All chats: [{id, title, msgs:[{r,t}]}], newest first. */
    private var chats = JSONArray()
    private var currentId: String = ""

    private val pickTrainingFile = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            val text = contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() } ?: ""
            if (text.trim().length >= 128) startKaggleRetrain(text)
            else addMessage(Role.SYSTEM, "Training file mein kam se kam 128 characters chahiye (isme ${text.trim().length} hain).")
        }
    }

    private val pickModelFile = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) importModel(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        prefs = getSharedPreferences("nano_llm_prefs", Context.MODE_PRIVATE)

        drawer = findViewById(R.id.drawer)
        toolbar = findViewById(R.id.toolbar)
        progress = findViewById(R.id.progress)
        kaggleBanner = findViewById(R.id.kaggleBanner)
        chatScroll = findViewById(R.id.chatScroll)
        chatContainer = findViewById(R.id.chatContainer)
        emptyState = findViewById(R.id.emptyState)
        inputBox = findViewById(R.id.inputBox)
        btnMode = findViewById(R.id.btnMode)
        chatList = findViewById(R.id.chatList)

        toolbar.setNavigationOnClickListener { drawer.openDrawer(GravityCompat.START) }
        toolbar.subtitle = "Model load ho raha hai..."

        btnMode.setOnClickListener { showModeMenu() }
        findViewById<ImageButton>(R.id.btnSend).setOnClickListener { send() }

        for (id in listOf(R.id.sug1, R.id.sug2, R.id.sug3)) {
            findViewById<Chip>(id).setOnClickListener { v ->
                setMode(Mode.ASK)
                inputBox.setText((v as Chip).text)
                send()
            }
        }

        findViewById<View>(R.id.btnNewChat).setOnClickListener { newChat(); drawer.closeDrawers() }
        findViewById<View>(R.id.navKaggle).setOnClickListener { drawer.closeDrawers(); showKaggleDialog() }
        findViewById<View>(R.id.navModel).setOnClickListener { drawer.closeDrawers(); showModelDialog() }
        findViewById<View>(R.id.navSettings).setOnClickListener { drawer.closeDrawers(); showSettingsDialog() }
        findViewById<View>(R.id.navShare).setOnClickListener { drawer.closeDrawers(); shareChat() }
        findViewById<View>(R.id.navUpdate).setOnClickListener {
            drawer.closeDrawers()
            UpdateChecker.check(this, bgExecutor, silent = false) { toast(it) }
        }
        findViewById<View>(R.id.navAbout).setOnClickListener { drawer.closeDrawers(); showAbout() }

        chatList.setOnItemClickListener { _, _, pos, _ ->
            openChat(chats.getJSONObject(pos).getString("id"))
            drawer.closeDrawers()
        }
        chatList.setOnItemLongClickListener { _, _, pos, _ ->
            confirmDeleteChat(pos); true
        }

        loadChats()

        activeModelFile = File(File(filesDir, "models").apply { mkdirs() }, "active_model.nllm")
        if (!activeModelFile.exists()) copyBundledDemoModel(activeModelFile)
        reloadModel(announce = false)

        if (prefs.getBoolean("auto_update", true)) {
            UpdateChecker.check(this, bgExecutor, silent = true) { toast(it) }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        bgExecutor.shutdown()
    }

    // ---------------------------------------------------------------- chats storage

    private fun loadChats() {
        chats = runCatching { JSONArray(prefs.getString("chats", "[]")) }.getOrDefault(JSONArray())
        // Migrate single history from the previous version.
        prefs.getString("history", null)?.let { old ->
            runCatching { JSONArray(old) }.getOrNull()?.takeIf { it.length() > 0 }?.let { msgs ->
                chats.put(JSONObject().put("id", newId()).put("title", "Purani chat").put("msgs", msgs))
            }
            prefs.edit().remove("history").apply()
        }
        val saved = prefs.getString("current_id", "") ?: ""
        if (findChat(saved) != null) openChat(saved) else newChat()
    }

    private fun saveChats() {
        prefs.edit().putString("chats", chats.toString()).putString("current_id", currentId).apply()
        refreshChatList()
    }

    private fun refreshChatList() {
        val titles = (0 until chats.length()).map { chats.getJSONObject(it).optString("title", "Chat") }
        val current = (0 until chats.length()).indexOfFirst { chats.getJSONObject(it).optString("id") == currentId }
        chatList.adapter = object : ArrayAdapter<String>(this, android.R.layout.simple_list_item_1, titles) {
            override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
                val v = super.getView(position, convertView, parent) as TextView
                v.setTextColor(ContextCompat.getColor(context, R.color.text))
                v.textSize = 14f
                v.maxLines = 1
                v.setBackgroundColor(
                    if (position == current) ContextCompat.getColor(context, R.color.surface_2) else 0
                )
                return v
            }
        }
    }

    private fun newId() = System.currentTimeMillis().toString(36) + (0..999).random()

    private fun findChat(id: String): JSONObject? {
        for (i in 0 until chats.length()) if (chats.getJSONObject(i).optString("id") == id) return chats.getJSONObject(i)
        return null
    }

    private fun currentMsgs(): JSONArray {
        val chat = findChat(currentId) ?: JSONObject().put("id", currentId).put("title", "New chat")
            .put("msgs", JSONArray()).also { insertFirst(it) }
        return chat.getJSONArray("msgs")
    }

    private fun insertFirst(chat: JSONObject) {
        val n = JSONArray().put(chat)
        for (i in 0 until chats.length()) n.put(chats.getJSONObject(i))
        chats = n
    }

    private fun newChat() {
        currentId = newId()
        chatContainer.removeAllViews()
        updateEmptyState()
        toolbar.title = "Nano-LLM"
        saveChats()
    }

    private fun openChat(id: String) {
        currentId = id
        chatContainer.removeAllViews()
        val chat = findChat(id)
        val msgs = chat?.optJSONArray("msgs") ?: JSONArray()
        for (i in 0 until msgs.length()) {
            val o = msgs.getJSONObject(i)
            val role = runCatching { Role.valueOf(o.getString("r")) }.getOrDefault(Role.SYSTEM)
            renderMessage(role, o.getString("t"))
        }
        toolbar.title = chat?.optString("title")?.takeIf { msgs.length() > 0 } ?: "Nano-LLM"
        updateEmptyState()
        saveChats()
    }

    private fun confirmDeleteChat(pos: Int) {
        val chat = chats.getJSONObject(pos)
        MaterialAlertDialogBuilder(this)
            .setTitle("Chat delete karein?")
            .setMessage("\"${chat.optString("title")}\" hamesha ke liye hat jayegi.")
            .setPositiveButton("Delete") { _, _ ->
                val id = chat.getString("id")
                chats.remove(pos)
                if (id == currentId) {
                    if (chats.length() > 0) openChat(chats.getJSONObject(0).getString("id")) else newChat()
                } else saveChats()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    // ---------------------------------------------------------------- sending

    private fun showModeMenu() {
        val pm = PopupMenu(this, btnMode)
        pm.menu.add(0, 0, 0, "Ask — ek sawaal")
        pm.menu.add(0, 1, 1, "Parallel — kai sawaal, | se alag")
        pm.menu.add(0, 2, 2, "Agent — goal do, tools use karega")
        pm.setOnMenuItemClickListener { setMode(Mode.values()[it.itemId]); true }
        pm.show()
    }

    private fun setMode(m: Mode) {
        mode = m
        btnMode.text = "${m.label} ▾"
        inputBox.hint = when (m) {
            Mode.ASK -> "Message Nano-LLM"
            Mode.PARALLEL -> "sawaal1 | sawaal2 | sawaal3"
            Mode.AGENT -> "Agent ka goal likho..."
        }
    }

    private fun send() {
        val text = inputBox.text.toString().trim()
        val tokens = prefs.getInt("max_tokens", 64)
        val threads = prefs.getInt("threads", 4)
        val temp = prefs.getFloat("temperature", 0.2f)
        when (mode) {
            Mode.PARALLEL -> {
                val spec = text.ifEmpty { "User: hello|User: status|User: parallel" }
                addMessage(Role.USER, spec)
                runTask { NativeEngine.nativeRunParallel(spec, tokens, maxOf(1, threads / 2)) }
            }
            Mode.AGENT -> {
                val goal = text.ifEmpty { "Check sysinfo and calc:25*4+10" }
                addMessage(Role.USER, "Agent: $goal")
                runTask { NativeEngine.nativeRunAgent(goal, tokens, threads) }
            }
            Mode.ASK -> {
                if (text.isEmpty()) return
                addMessage(Role.USER, text)
                runTask { NativeEngine.nativeRunPrompt(text, tokens, threads, temp) }
            }
        }
        inputBox.setText("")
    }

    private fun runTask(work: () -> String) {
        val chatId = currentId
        setBusy(true)
        val thinking = renderMessage(Role.BOT, "…")
        bgExecutor.execute {
            val res = try { work() } catch (e: Throwable) { "[ERR] ${e.message}" }
            runOnUiThread {
                setBusy(false)
                chatContainer.removeView(thinking)
                if (chatId == currentId) {
                    addMessage(Role.BOT, res)
                } else {
                    findChat(chatId)?.getJSONArray("msgs")?.put(JSONObject().put("r", "BOT").put("t", res))
                    saveChats()
                }
            }
        }
    }

    private fun setBusy(on: Boolean) {
        val n = if (on) busy.incrementAndGet() else busy.decrementAndGet()
        progress.visibility = if (n > 0) View.VISIBLE else View.GONE
    }

    private fun addMessage(role: Role, text: String) {
        renderMessage(role, text)
        val msgs = currentMsgs()
        msgs.put(JSONObject().put("r", role.name).put("t", text))
        while (msgs.length() > 300) msgs.remove(0)
        val chat = findChat(currentId)
        if (chat != null && role == Role.USER && chat.optString("title") == "New chat") {
            val title = text.lines().first().take(40)
            chat.put("title", title)
            toolbar.title = title
        }
        updateEmptyState()
        saveChats()
    }

    private fun updateEmptyState() {
        emptyState.visibility = if (chatContainer.childCount == 0) View.VISIBLE else View.GONE
    }

    /** Draws a message: user = rounded bubble on the right, bot = plain full-width text. */
    private fun renderMessage(role: Role, text: String): View {
        val dp = resources.displayMetrics.density
        val tv = TextView(this).apply {
            this.text = text
            setLineSpacing(0f, 1.15f)
            when (role) {
                Role.USER -> {
                    textSize = 16f
                    setBackgroundResource(R.drawable.bubble_user)
                    setTextColor(ContextCompat.getColor(context, R.color.text))
                    setPadding((16 * dp).toInt(), (10 * dp).toInt(), (16 * dp).toInt(), (10 * dp).toInt())
                }
                Role.BOT -> {
                    textSize = 16f
                    setTextColor(ContextCompat.getColor(context, R.color.text))
                    setPadding((4 * dp).toInt(), (6 * dp).toInt(), (4 * dp).toInt(), (6 * dp).toInt())
                }
                Role.SYSTEM -> {
                    textSize = 12f
                    typeface = Typeface.MONOSPACE
                    setBackgroundResource(R.drawable.bubble_system)
                    setTextColor(ContextCompat.getColor(context, R.color.text_dim))
                    setPadding((12 * dp).toInt(), (8 * dp).toInt(), (12 * dp).toInt(), (8 * dp).toInt())
                }
            }
            setOnLongClickListener { copyToClipboard(text); true }
        }

        val view: View = if (role == Role.BOT) {
            LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                val avatar = TextView(context).apply {
                    this.text = "N"
                    gravity = Gravity.CENTER
                    textSize = 13f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(ContextCompat.getColor(context, R.color.bg))
                    setBackgroundResource(R.drawable.logo_circle)
                }
                addView(avatar, LinearLayout.LayoutParams((26 * dp).toInt(), (26 * dp).toInt()).apply {
                    topMargin = (4 * dp).toInt(); marginEnd = (10 * dp).toInt()
                })
                addView(tv, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            }
        } else tv

        val lp = LinearLayout.LayoutParams(
            if (role == Role.BOT) LinearLayout.LayoutParams.MATCH_PARENT else LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        ).apply {
            topMargin = (14 * dp).toInt()
            gravity = when (role) {
                Role.USER -> Gravity.END
                Role.BOT -> Gravity.START
                Role.SYSTEM -> Gravity.CENTER_HORIZONTAL
            }
            if (role == Role.USER) marginStart = (56 * dp).toInt()
        }
        chatContainer.addView(view, lp)
        updateEmptyState()
        chatScroll.post { chatScroll.fullScroll(ScrollView.FOCUS_DOWN) }
        return view
    }

    private fun chatAsText(): String = buildString {
        val msgs = findChat(currentId)?.optJSONArray("msgs") ?: return@buildString
        for (i in 0 until msgs.length()) {
            val o = msgs.getJSONObject(i)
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

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_LONG).show()

    // ---------------------------------------------------------------- model

    private fun reloadModel(announce: Boolean) {
        setBusy(true)
        bgExecutor.execute {
            val status = NativeEngine.nativeLoadModel(activeModelFile.absolutePath)
            runOnUiThread {
                setBusy(false)
                lastModelStatus = status
                val mb = activeModelFile.length() / (1024.0 * 1024.0)
                toolbar.subtitle = if (status.startsWith("OK")) "Model ready • %.1f MB".format(mb) else "Model load fail"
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
                    "Demo model bahut chhota hai, isliye jawab random lagte hain. Kaggle training karo ya apna .nllm (≤ 50 MB) import karo."
            )
            .setPositiveButton("Import .nllm") { _, _ -> pickModelFile.launch("*/*") }
            .setNeutralButton("Reset demo") { _, _ ->
                copyBundledDemoModel(activeModelFile)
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
                    String(magic, Charsets.US_ASCII) != "NLLM" -> { tmp.delete(); "Ye .nllm model file nahi hai." }
                    tmp.length() > 50L * 1024 * 1024 -> { tmp.delete(); "Model 50 MB se bada hai." }
                    else -> {
                        if (!tmp.renameTo(activeModelFile)) {
                            tmp.copyTo(activeModelFile, overwrite = true); tmp.delete()
                        }
                        null
                    }
                }
            } catch (e: Exception) {
                "Import fail: ${e.message}"
            }
            runOnUiThread {
                setBusy(false)
                if (msg != null) toast(msg) else reloadModel(announce = true)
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
        sTemp.value = Math.round(prefs.getFloat("temperature", 0.2f).coerceIn(0f, 1.5f) * 10) / 10f
        sThreads.value = prefs.getInt("threads", 4).coerceIn(1, 8).toFloat()
        swUpdate.isChecked = prefs.getBoolean("auto_update", true)

        fun refresh() {
            lblTokens.text = "Max tokens (jawab ki lambai): ${sTokens.value.toInt()}"
            lblTemp.text = "Temperature (creativity): ${"%.1f".format(sTemp.value)}"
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

    private fun showKaggleDialog() {
        val view = layoutInflater.inflate(R.layout.dialog_kaggle, null)
        val userField = view.findViewById<EditText>(R.id.kUser)
        val keyField = view.findViewById<EditText>(R.id.kKey)
        val status = view.findViewById<TextView>(R.id.kStatus)
        val hint = view.findViewById<TextView>(R.id.kHint)
        userField.setText(prefs.getString("kaggle_user", ""))
        keyField.setText(prefs.getString("kaggle_key", ""))

        val inputLen = inputBox.text.toString().trim().length
        hint.text = "Training data: '.txt file chuno', YA message box mein kam se kam 128 characters likh ke " +
            "'Message box text' dabao. (Abhi message box mein $inputLen characters hain.)"

        fun saveCreds() = prefs.edit()
            .putString("kaggle_user", userField.text.toString().trim())
            .putString("kaggle_key", keyField.text.toString().trim())
            .apply()

        fun setStatus(ok: Boolean?, msg: String) {
            status.text = msg
            status.setTextColor(
                ContextCompat.getColor(
                    this, when (ok) { true -> R.color.green; false -> R.color.error; null -> R.color.text_dim }
                )
            )
        }

        view.findViewById<MaterialButton>(R.id.kTest).setOnClickListener {
            saveCreds()
            setStatus(null, "Check ho raha hai...")
            val trainer = KaggleTrainer(userField.text.toString().trim(), keyField.text.toString().trim())
            bgExecutor.execute {
                val (ok, msg) = trainer.testConnection()
                runOnUiThread { setStatus(ok, msg) }
            }
        }

        MaterialAlertDialogBuilder(this)
            .setTitle("Kaggle training")
            .setView(view)
            .setPositiveButton(".txt file chuno") { _, _ ->
                saveCreds()
                pickTrainingFile.launch("text/*")
            }
            .setNeutralButton("Message box text") { _, _ ->
                saveCreds()
                val txt = inputBox.text.toString()
                if (txt.trim().length < 128) {
                    toast("Message box mein kam se kam 128 characters chahiye (abhi ${txt.trim().length} hain).")
                } else {
                    inputBox.setText("")
                    startKaggleRetrain(txt)
                }
            }
            .setNegativeButton("Close", null)
            .show()
    }

    private fun showKaggleBanner(text: String?) {
        if (text == null) {
            kaggleBanner.visibility = View.GONE
        } else {
            kaggleBanner.text = text
            kaggleBanner.visibility = View.VISIBLE
        }
    }

    private fun startKaggleRetrain(trainingText: String) {
        val user = prefs.getString("kaggle_user", "") ?: ""
        val key = prefs.getString("kaggle_key", "") ?: ""
        if (user.isBlank() || key.isBlank()) {
            toast("Pehle Kaggle username aur API key daalo.")
            showKaggleDialog()
            return
        }

        showKaggleBanner("☁ Kaggle: connection check ho raha hai...")
        setBusy(true)
        bgExecutor.execute {
            val trainer = KaggleTrainer(user, key)
            val (ok, msg) = trainer.testConnection()
            if (!ok) {
                runOnUiThread {
                    setBusy(false)
                    showKaggleBanner(null)
                    addMessage(Role.SYSTEM, "Kaggle connect nahi hua: $msg")
                }
                return@execute
            }
            runOnUiThread {
                addMessage(Role.SYSTEM, "Kaggle $msg — training shuru (${trainingText.length} characters).")
                showKaggleBanner("☁ Kaggle: training shuru ho rahi hai...")
            }
            trainer.trainAndReplaceModel(
                trainingText = trainingText,
                steps = 400,
                activeModelFile = activeModelFile,
                onProgress = { p -> runOnUiThread { showKaggleBanner("☁ $p") } },
                onModelReplaced = { _, sizeMb ->
                    runOnUiThread {
                        setBusy(false)
                        showKaggleBanner(null)
                        addMessage(Role.SYSTEM, "Kaggle training complete ✓ Naya model (${"%.2f".format(sizeMb)} MB) lag gaya.")
                        reloadModel(announce = true)
                    }
                },
                onError = { err ->
                    runOnUiThread {
                        setBusy(false)
                        showKaggleBanner(null)
                        addMessage(Role.SYSTEM, "Kaggle training fail: $err")
                    }
                }
            )
        }
    }
}
