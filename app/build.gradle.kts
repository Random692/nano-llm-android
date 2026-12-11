plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// CI sets these. Every GitHub Actions run gets a higher build number, which the app
// compares against the latest GitHub Release to offer an update.
val ciBuildNumber = System.getenv("BUILD_NUMBER")?.toIntOrNull() ?: 1
val updateRepo = System.getenv("GITHUB_REPOSITORY") ?: "Random692/nano-llm-android"
val keystorePath: String? = System.getenv("SIGNING_KEYSTORE_PATH")

android {
    namespace = "com.nanollm.os"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.nanollm.os"
        minSdk = 26
        targetSdk = 34
        versionCode = ciBuildNumber
        versionName = "1.$ciBuildNumber"
        buildConfigField("String", "UPDATE_REPO", "\"$updateRepo\"")

        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    signingConfigs {
        if (keystorePath != null && file(keystorePath).exists()) {
            create("stable") {
                storeFile = file(keystorePath)
                storePassword = System.getenv("SIGNING_STORE_PASSWORD")
                keyAlias = System.getenv("SIGNING_KEY_ALIAS")
                keyPassword = System.getenv("SIGNING_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Same key on every build so installed apps can update in place.
            signingConfig = signingConfigs.findByName("stable") ?: signingConfigs.getByName("debug")
        }
    }

    buildFeatures {
        buildConfig = true
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.activity:activity-ktx:1.9.1")
    implementation("com.google.android.material:material:1.12.0")
}
