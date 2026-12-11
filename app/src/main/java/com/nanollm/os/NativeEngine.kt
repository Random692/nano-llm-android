package com.nanollm.os

object NativeEngine {
    init {
        System.loadLibrary("nanollm")
    }

    external fun nativeLoadModel(path: String): String
    external fun nativeRunPrompt(prompt: String, maxTokens: Int, threads: Int, temp: Float): String
    external fun nativeRunParallel(pipeSeparatedPrompts: String, maxTokens: Int, threadsPerWorker: Int): String
    external fun nativeRunAgent(goal: String, maxTokens: Int, threads: Int): String
}
