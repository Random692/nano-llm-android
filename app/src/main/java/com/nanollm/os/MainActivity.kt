package com.nanollm.os

import android.app.AlertDialog
import android.content.Context
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors

/**
 * MainActivity — Built-in Virtual Android Terminal Emulator for Nano-LLM OS (No Termux needed).
 *
 * Supports:
 *  - Single-prompt ARM64 NEON inference
 *  - Parallel multi-worker execution (`prompt1 | prompt2 | prompt3`)
 *  - Agentic Mode (ReAct loop + local tools)
 *  - Background Kaggle GPU auto-retrain that automatically replaces & hot-reloads active_model.nllm
 */
class MainActivity : AppCompatActivity() {

    private lateinit var terminalOutput: TextView
    private lateinit var terminalScroll: ScrollView
    private lateinit var inputBox: EditText

    private val bgExecutor = Executors.newFixedThreadPool(2)
    private lateinit var activeModelFile: File

    private val pickTrainingFile = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) {
            val text = contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() } ?: ""
            if (text.isNotBlank()) {
                startKaggleRetrain(text)
            } else {
                appendTerminal("[ERR] Selected training file was empty.")
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        terminalOutput = findViewById(R.id.terminalOutput)
        terminalScroll = findViewById(R.id.terminalScroll)
        inputBox = findViewById(R.id.inputBox)

        activeModelFile = File(File(filesDir, "models").apply { mkdirs() }, "active_model.nllm")
        if (!activeModelFile.exists()) {
            copyBundledDemoModel(activeModelFile)
        }

        appendTerminal("Nano-LLM Android Virtual Emulator OS v1.0")
        appendTerminal("Initializing ARM64 NEON Q8_0 engine...")
        bgExecutor.execute {
            val status = NativeEngine.nativeLoadModel(activeModelFile.absolutePath)
            runOnUiThread { appendTerminal(status) }
        }

        findViewById<Button>(R.id.btnAsk).setOnClickListener {
            val prompt = inputBox.text.toString().trim()
            if (prompt.isEmpty()) return@setOnClickListener
            appendTerminal("\nnano-os> ask $prompt")
            bgExecutor.execute {
                val res = NativeEngine.nativeRunPrompt(prompt, 64, 4, 0.2f)
                runOnUiThread { appendTerminal(res) }
            }
        }

        findViewById<Button>(R.id.btnParallel).setOnClickListener {
            val spec = inputBox.text.toString().trim().ifEmpty { "User: hello|User: status|User: parallel" }
            appendTerminal("\nnano-os> parallel $spec")
            bgExecutor.execute {
                val res = NativeEngine.nativeRunParallel(spec, 48, 2)
                runOnUiThread { appendTerminal(res) }
            }
        }

        findViewById<Button>(R.id.btnAgent).setOnClickListener {
            val goal = inputBox.text.toString().trim().ifEmpty { "Check sysinfo and calc:25*4+10" }
            appendTerminal("\nnano-os> agent $goal")
            bgExecutor.execute {
                val res = NativeEngine.nativeRunAgent(goal, 64, 4)
                runOnUiThread { appendTerminal(res) }
            }
        }

        findViewById<Button>(R.id.btnKaggleTrain).setOnClickListener {
            showKaggleRetrainMenu()
        }
    }

    private fun showKaggleRetrainMenu() {
        val prefs = getSharedPreferences("nano_llm_prefs", Context.MODE_PRIVATE)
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

        AlertDialog.Builder(this)
            .setTitle("Kaggle Background Auto-Retrain")
            .setMessage("Your data trains on Kaggle GPU in the background and automatically replaces active_model.nllm inside this app.")
            .setView(layout)
            .setPositiveButton("Pick .txt File & Train") { _, _ ->
                prefs.edit()
                    .putString("kaggle_user", userField.text.toString().trim())
                    .putString("kaggle_key", keyField.text.toString().trim())
                    .apply()
                pickTrainingFile.launch("text/*")
            }
            .setNeutralButton("Use Input Box Text") { _, _ ->
                prefs.edit()
                    .putString("kaggle_user", userField.text.toString().trim())
                    .putString("kaggle_key", keyField.text.toString().trim())
                    .apply()
                startKaggleRetrain(inputBox.text.toString())
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun startKaggleRetrain(trainingText: String) {
        val prefs = getSharedPreferences("nano_llm_prefs", Context.MODE_PRIVATE)
        val user = prefs.getString("kaggle_user", "") ?: ""
        val key = prefs.getString("kaggle_key", "") ?: ""

        appendTerminal("\n=== Starting Background Kaggle GPU Retrain ===")
        bgExecutor.execute {
            val trainer = KaggleTrainer(user, key)
            trainer.trainAndReplaceModel(
                trainingText = trainingText,
                steps = 400,
                activeModelFile = activeModelFile,
                onProgress = { msg -> runOnUiThread { appendTerminal(msg) } },
                onModelReplaced = { newFile, sizeMb ->
                    val reloadMsg = NativeEngine.nativeLoadModel(newFile.absolutePath)
                    runOnUiThread {
                        appendTerminal("[SUCCESS] Model replaced (${"%.2f".format(sizeMb)} MB) & hot-reloaded!")
                        appendTerminal(reloadMsg)
                    }
                },
                onError = { err -> runOnUiThread { appendTerminal("[ERR] $err") } }
            )
        }
    }

    private fun copyBundledDemoModel(dest: File) {
        assets.open("starter_demo.nllm").use { input ->
            FileOutputStream(dest).use { output -> input.copyTo(output) }
        }
    }

    private fun appendTerminal(line: String) {
        terminalOutput.append("$line\n")
        terminalScroll.post { terminalScroll.fullScroll(ScrollView.FOCUS_DOWN) }
    }
}
