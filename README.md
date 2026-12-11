# Nano-LLM Android APK — Virtual Emulator OS + Kaggle API Auto-Retrain

Run your `<= 50 MB` Q8_0 Nano-LLM **without Termux** inside a standalone Android APK featuring:
1. **Built-in Virtual Terminal Emulator UI** (`MainActivity.kt`) for `Ask`, `Parallel` multi-worker execution, and `Agentic Mode`.
2. **Native ARM64 NEON C11 Engine via JNI** (`nano_llm_os.c` + `nano_llm_jni.c`) — zero external runtime dependencies, shared `mmap()` weights across parallel workers.
3. **Background Kaggle GPU Auto-Retrain & Hot-Swap** (`KaggleTrainer.kt`) — pick any `.txt` training file on your phone (or paste text), push it to a private Kaggle GPU kernel via `POST https://www.kaggle.com/api/v1/kernels/push`, poll status in the background, download the newly trained `<= 50 MB` `.nllm` file automatically, replace `active_model.nllm`, and hot-reload the engine live.

---

## How to Build the Installable `.apk` (No PC Needed via GitHub Actions)

1. Create a new repository on GitHub (can be private) and upload the unzipped contents of `nano-llm-android-apk-project.zip`.
2. Open the **Actions** tab in your GitHub repo and run **Build Android APK** (or it runs automatically on push).
3. Download the `Nano-LLM-OS-APK` artifact (`app-debug.apk`) directly to your Android phone and tap to install.

*(If you have a PC with Android Studio, just open the unzipped folder and click **Build -> Build APK(s)**.)*

---

## How to Use Kaggle Auto-Retrain Inside the App

1. Get your Kaggle `username` and `API key` from **Kaggle -> Settings -> API -> Create New Token** (`kaggle.json`).
2. Open **Nano-LLM OS** on your Android phone and tap **Kaggle Train**.
3. Enter your Kaggle username and API key (stored locally on your device in private app preferences).
4. Tap **Pick .txt File & Train** (or **Use Input Box Text**).
5. The app compresses your data, launches a private GPU training kernel on Kaggle, polls progress in the virtual emulator console, downloads the finished `nano_50mb.nllm`, validates the `NLLM` header and `<= 50 MB` budget, replaces `active_model.nllm`, and hot-reloads the model automatically.
