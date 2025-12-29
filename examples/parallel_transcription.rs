//! Example demonstrating parallel transcription with `full_parallel()`.
//!
//! This example shows how to use `whisper_full_parallel()` to transcribe audio
//! using multiple processors for potentially faster transcription of longer audio files.
//!
//! # Usage
//! ```bash
//! # Download model first
//! ./sys/whisper.cpp/models/download-ggml-model.sh tiny.en
//!
//! # Run example
//! cargo run --example parallel_transcription ./sys/whisper.cpp/models/ggml-tiny.en.bin ./sys/whisper.cpp/samples/jfk.wav 2
//! ```
//!
//! # Notes
//! - `full_parallel()` splits audio into chunks and processes them in parallel
//! - Results are stored in the context's default state (not a separate state)
//! - Not thread-safe if called in parallel on the same context
//! - Accuracy may be slightly worse at chunk boundaries

use std::env;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "Usage: {} <model_path> <wav_path> [n_processors]",
            args[0]
        );
        eprintln!("  n_processors: number of parallel processors (default: 2)");
        std::process::exit(1);
    }

    let model_path = &args[1];
    let wav_path = &args[2];
    let n_processors: i32 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);

    println!("Loading model from: {}", model_path);
    // Must use new_with_params_and_state for full_parallel - it requires the default state
    let ctx = WhisperContext::new_with_params_and_state(model_path, WhisperContextParameters::default())
        .expect("failed to load model");

    println!("Loading audio from: {}", wav_path);
    let reader = hound::WavReader::open(wav_path).expect("failed to open wav file");
    let spec = reader.spec();
    println!(
        "Audio: {} Hz, {} channels, {} bits",
        spec.sample_rate, spec.channels, spec.bits_per_sample
    );

    let samples: Vec<i16> = reader
        .into_samples::<i16>()
        .map(|s| s.expect("failed to read sample"))
        .collect();

    // Convert to f32
    let mut float_samples = vec![0.0f32; samples.len()];
    whisper_rs::convert_integer_to_float_audio(&samples, &mut float_samples)
        .expect("failed to convert audio");

    // Convert stereo to mono if needed
    let float_samples = if spec.channels == 2 {
        whisper_rs::convert_stereo_to_mono_audio(&float_samples)
            .expect("failed to convert to mono")
    } else {
        float_samples
    };

    println!(
        "Audio duration: {:.2}s",
        float_samples.len() as f64 / 16000.0
    );

    // Create params
    let params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

    // Run parallel transcription
    println!(
        "\nRunning full_parallel with {} processors...\n",
        n_processors
    );
    let start = std::time::Instant::now();

    ctx.full_parallel(params, &float_samples, n_processors)
        .expect("failed to run parallel transcription");

    let elapsed = start.elapsed();
    println!("Transcription completed in {:.2}s\n", elapsed.as_secs_f64());

    // Get results using context-level accessors
    let n_segments = ctx.full_n_segments();
    println!("Transcription ({} segments):", n_segments);
    println!("{}", "-".repeat(60));

    for i in 0..n_segments {
        let t0 = ctx.full_get_segment_t0(i);
        let t1 = ctx.full_get_segment_t1(i);
        let text = ctx
            .full_get_segment_text(i)
            .expect("failed to get segment text");

        // Get token count for this segment
        let n_tokens = ctx.full_n_tokens(i);

        println!(
            "[{:6.2}s - {:6.2}s] ({} tokens):{}",
            t0 as f64 / 100.0,
            t1 as f64 / 100.0,
            n_tokens,
            text
        );
    }

    println!("{}", "-".repeat(60));
    println!("\nLanguage ID: {}", ctx.full_lang_id());
}
