use std::borrow::Cow;
use std::ffi::{c_int, CStr};
use std::sync::Arc;

use crate::{
    FullParams, WhisperContextParameters, WhisperError, WhisperInnerContext, WhisperState,
    WhisperTokenData, WhisperTokenId,
};

pub struct WhisperContext {
    ctx: Arc<WhisperInnerContext>,
}

impl WhisperContext {
    fn wrap(ctx: WhisperInnerContext) -> Self {
        Self { ctx: Arc::new(ctx) }
    }

    /// Create a new WhisperContext from a file, with parameters.
    /// This version does NOT create a default state.
    ///
    /// # Arguments
    /// * path: The path to the model file.
    /// * parameters: A parameter struct containing the parameters to use.
    ///
    /// # Returns
    /// Ok(Self) on success, Err(WhisperError) on failure.
    ///
    /// # C++ equivalent
    /// `struct whisper_context * whisper_init_from_file_with_params_no_state(const char * path_model, struct whisper_context_params params);`
    pub fn new_with_params(
        path: &str,
        parameters: WhisperContextParameters,
    ) -> Result<Self, WhisperError> {
        let ctx = WhisperInnerContext::new_with_params(path, parameters)?;
        Ok(Self::wrap(ctx))
    }

    /// Create a new WhisperContext from a file, with parameters and default state.
    /// This version DOES create a default state, which is required for `full_parallel()`.
    ///
    /// Use this constructor if you plan to use `full_parallel()` for parallel transcription.
    ///
    /// # Arguments
    /// * path: The path to the model file.
    /// * parameters: A parameter struct containing the parameters to use.
    ///
    /// # Returns
    /// Ok(Self) on success, Err(WhisperError) on failure.
    ///
    /// # C++ equivalent
    /// `struct whisper_context * whisper_init_from_file_with_params(const char * path_model, struct whisper_context_params params);`
    pub fn new_with_params_and_state(
        path: &str,
        parameters: WhisperContextParameters,
    ) -> Result<Self, WhisperError> {
        let ctx = WhisperInnerContext::new_with_params_and_state(path, parameters)?;
        Ok(Self::wrap(ctx))
    }

    /// Create a new WhisperContext from a buffer.
    /// This version does NOT create a default state.
    ///
    /// # Arguments
    /// * buffer: The buffer containing the model.
    ///
    /// # Returns
    /// Ok(Self) on success, Err(WhisperError) on failure.
    ///
    /// # C++ equivalent
    /// `struct whisper_context * whisper_init_from_buffer_with_params_no_state(void * buffer, size_t buffer_size, struct whisper_context_params params);`
    pub fn new_from_buffer_with_params(
        buffer: &[u8],
        parameters: WhisperContextParameters,
    ) -> Result<Self, WhisperError> {
        let ctx = WhisperInnerContext::new_from_buffer_with_params(buffer, parameters)?;
        Ok(Self::wrap(ctx))
    }

    /// Create a new WhisperContext from a buffer, with default state.
    /// This version DOES create a default state, which is required for `full_parallel()`.
    ///
    /// Use this constructor if you plan to use `full_parallel()` for parallel transcription.
    ///
    /// # Arguments
    /// * buffer: The buffer containing the model.
    ///
    /// # Returns
    /// Ok(Self) on success, Err(WhisperError) on failure.
    ///
    /// # C++ equivalent
    /// `struct whisper_context * whisper_init_from_buffer_with_params(void * buffer, size_t buffer_size, struct whisper_context_params params);`
    pub fn new_from_buffer_with_params_and_state(
        buffer: &[u8],
        parameters: WhisperContextParameters,
    ) -> Result<Self, WhisperError> {
        let ctx = WhisperInnerContext::new_from_buffer_with_params_and_state(buffer, parameters)?;
        Ok(Self::wrap(ctx))
    }

    /// Convert the provided text into tokens.
    ///
    /// # Arguments
    /// * text: The text to convert.
    ///
    /// # Returns
    /// `Ok(Vec<WhisperTokenId>)` on success, `Err(WhisperError)` on failure.
    ///
    /// # C++ equivalent
    /// `int whisper_tokenize(struct whisper_context * ctx, const char * text, whisper_token * tokens, int n_max_tokens);`
    pub fn tokenize(
        &self,
        text: &str,
        max_tokens: usize,
    ) -> Result<Vec<WhisperTokenId>, WhisperError> {
        self.ctx.tokenize(text, max_tokens)
    }

    /// Get n_vocab.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_n_vocab        (struct whisper_context * ctx)`
    pub fn n_vocab(&self) -> c_int {
        self.ctx.n_vocab()
    }

    /// Get n_text_ctx.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_n_text_ctx     (struct whisper_context * ctx);`
    pub fn n_text_ctx(&self) -> c_int {
        self.ctx.n_text_ctx()
    }

    /// Get n_audio_ctx.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_n_audio_ctx     (struct whisper_context * ctx);`
    pub fn n_audio_ctx(&self) -> c_int {
        self.ctx.n_audio_ctx()
    }

    /// Does this model support multiple languages?
    ///
    /// # C++ equivalent
    /// `int whisper_is_multilingual(struct whisper_context * ctx)`
    pub fn is_multilingual(&self) -> bool {
        self.ctx.is_multilingual()
    }

    /// Get model_n_vocab.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_vocab      (struct whisper_context * ctx);`
    pub fn model_n_vocab(&self) -> c_int {
        self.ctx.model_n_vocab()
    }

    /// Get model_n_audio_ctx.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_audio_ctx    (struct whisper_context * ctx)`
    pub fn model_n_audio_ctx(&self) -> c_int {
        self.ctx.model_n_audio_ctx()
    }

    /// Get model_n_audio_state.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_audio_state(struct whisper_context * ctx);`
    pub fn model_n_audio_state(&self) -> c_int {
        self.ctx.model_n_audio_state()
    }

    /// Get model_n_audio_head.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_audio_head (struct whisper_context * ctx);`
    pub fn model_n_audio_head(&self) -> c_int {
        self.ctx.model_n_audio_head()
    }

    /// Get model_n_audio_layer.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_audio_layer(struct whisper_context * ctx);`
    pub fn model_n_audio_layer(&self) -> c_int {
        self.ctx.model_n_audio_layer()
    }

    /// Get model_n_text_ctx.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_text_ctx     (struct whisper_context * ctx)`
    pub fn model_n_text_ctx(&self) -> c_int {
        self.ctx.model_n_text_ctx()
    }

    /// Get model_n_text_state.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_text_state (struct whisper_context * ctx);`
    pub fn model_n_text_state(&self) -> c_int {
        self.ctx.model_n_text_state()
    }

    /// Get model_n_text_head.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_text_head  (struct whisper_context * ctx);`
    pub fn model_n_text_head(&self) -> c_int {
        self.ctx.model_n_text_head()
    }

    /// Get model_n_text_layer.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_text_layer (struct whisper_context * ctx);`
    pub fn model_n_text_layer(&self) -> c_int {
        self.ctx.model_n_text_layer()
    }

    /// Get model_n_mels.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_n_mels       (struct whisper_context * ctx);`
    pub fn model_n_mels(&self) -> c_int {
        self.ctx.model_n_mels()
    }

    /// Get model_ftype.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_ftype          (struct whisper_context * ctx);`
    pub fn model_ftype(&self) -> c_int {
        self.ctx.model_ftype()
    }

    /// Get model_type.
    ///
    /// # Returns
    /// c_int
    ///
    /// # C++ equivalent
    /// `int whisper_model_type         (struct whisper_context * ctx);`
    pub fn model_type(&self) -> c_int {
        self.ctx.model_type()
    }

    // --- begin model_type_readable ---
    /// Undocumented but exposed function in the C++ API.
    ///
    /// # Returns
    /// * On success: `Ok(&[u8])`
    /// * On error: `Err(WhisperError::NullPointer)`
    ///
    /// # C++ equivalent
    /// `const char * whisper_model_type_readable(struct whisper_context * ctx);`
    pub fn model_type_readable_bytes(&self) -> Result<&[u8], WhisperError> {
        self.ctx.model_type_readable_bytes()
    }
    /// Undocumented but exposed function in the C++ API.
    ///
    /// # Returns
    /// * On success: `Ok(&str)`
    /// * On error: `Err(WhisperError::NullPointer)` or `Err(WhisperError::InvalidUtf8)`
    ///
    /// # C++ equivalent
    /// `const char * whisper_model_type_readable(struct whisper_context * ctx);`
    pub fn model_type_readable_str(&self) -> Result<&str, WhisperError> {
        self.ctx.model_type_readable_str()
    }

    /// Undocumented but exposed function in the C++ API.
    ///
    /// This function differs from [`Self::model_type_readable_str`] in that it ignores invalid UTF-8 bytes in the input,
    /// and instead replaces them with the Unicode replacement character.
    ///
    /// # Returns
    /// * On success: `Ok(Cow<str>)`
    /// * On error: `Err(WhisperError::NullPointer)`
    ///
    /// # C++ equivalent
    /// `const char * whisper_model_type_readable(struct whisper_context * ctx);`
    pub fn model_type_readable_str_lossy(&self) -> Result<Cow<'_, str>, WhisperError> {
        self.ctx.model_type_readable_str_lossy()
    }
    // --- end model_type_readable ---

    // --- begin token functions ---
    /// Convert a token ID to a byte array.
    ///
    /// **Danger**: this function is liable to throw a C++ exception if you pass an out-of-bounds index.
    /// There is no way to check if your index is in bounds from Rust.
    /// C++ exceptions *cannot* be caught and *will* cause the Rust runtime to abort your program.
    /// Use this function and its siblings with extreme caution.
    ///
    /// # Arguments
    /// * `token_id`: ID of the token.
    ///
    /// # Returns
    /// * On success: `Ok(&[u8])`
    /// * On out-of-bounds index: foreign runtime exception, causing your entire program to abort.
    /// * On other error: `Err(WhisperError::NullPointer)`
    ///
    /// # C++ equivalent
    /// `const char * whisper_token_to_str(struct whisper_context * ctx, whisper_token token)`
    pub fn token_to_bytes(&self, token_id: WhisperTokenId) -> Result<&[u8], WhisperError> {
        self.ctx.token_to_bytes(token_id)
    }

    /// Convert a token ID to a string.
    ///
    /// **Danger**: this function is liable to throw a C++ exception if you pass an out-of-bounds index.
    /// See [`Self::token_to_bytes`] for more information.
    ///
    /// # Arguments
    /// * `token_id`: ID of the token.
    ///
    /// # Returns
    /// * On success: `Ok(&str)`
    /// * On out-of-bounds index: foreign runtime exception, causing your entire program to abort.
    /// * On other error: `Err(WhisperError::NullPointer)` or `Err(WhisperError::InvalidUtf8)`
    ///
    /// # C++ equivalent
    /// `const char * whisper_token_to_str(struct whisper_context * ctx, whisper_token token)`
    pub fn token_to_str(&self, token_id: WhisperTokenId) -> Result<&str, WhisperError> {
        self.ctx.token_to_str(token_id)
    }

    /// Convert a token ID to a string.
    ///
    /// This function differs from [`Self::token_to_str`] in that it ignores invalid UTF-8 bytes in the input,
    /// and instead replaces them with the Unicode replacement character.
    ///
    /// **Danger**: this function is liable to throw a C++ exception if you pass an out-of-bounds index.
    /// See [`Self::token_to_bytes`] for more information.
    ///
    /// # Arguments
    /// * `token_id`: ID of the token.
    ///
    /// # Returns
    /// * On success: `Ok(Cow<str>)`
    /// * On out-of-bounds index: foreign runtime exception, causing your entire program to abort.
    /// * On other error: `Err(WhisperError::NullPointer)`
    ///
    /// # C++ equivalent
    /// `const char * whisper_token_to_str(struct whisper_context * ctx, whisper_token token)`
    pub fn token_to_str_lossy(
        &self,
        token_id: WhisperTokenId,
    ) -> Result<Cow<'_, str>, WhisperError> {
        self.ctx.token_to_str_lossy(token_id)
    }

    /// Get the ID of the eot token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_eot (struct whisper_context * ctx)`
    pub fn token_eot(&self) -> WhisperTokenId {
        self.ctx.token_eot()
    }

    /// Get the ID of the sot token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_sot (struct whisper_context * ctx)`
    pub fn token_sot(&self) -> WhisperTokenId {
        self.ctx.token_sot()
    }

    /// Get the ID of the solm token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_solm(struct whisper_context * ctx)`
    pub fn token_solm(&self) -> WhisperTokenId {
        self.ctx.token_solm()
    }

    /// Get the ID of the prev token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_prev(struct whisper_context * ctx)`
    pub fn token_prev(&self) -> WhisperTokenId {
        self.ctx.token_prev()
    }

    /// Get the ID of the nosp token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_nosp(struct whisper_context * ctx)`
    pub fn token_nosp(&self) -> WhisperTokenId {
        self.ctx.token_nosp()
    }

    /// Get the ID of the not token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_not (struct whisper_context * ctx)`
    pub fn token_not(&self) -> WhisperTokenId {
        self.ctx.token_not()
    }

    /// Get the ID of the beg token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_beg (struct whisper_context * ctx)`
    pub fn token_beg(&self) -> WhisperTokenId {
        self.ctx.token_beg()
    }

    /// Get the ID of a specified language token
    ///
    /// # Arguments
    /// * lang_id: ID of the language
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_lang(struct whisper_context * ctx, int lang_id)`
    pub fn token_lang(&self, lang_id: c_int) -> WhisperTokenId {
        self.ctx.token_lang(lang_id)
    }
    // --- end token functions ---

    /// Print performance statistics to stderr.
    ///
    /// # C++ equivalent
    /// `void whisper_print_timings(struct whisper_context * ctx)`
    pub fn print_timings(&self) {
        self.ctx.print_timings()
    }

    /// Reset performance statistics.
    ///
    /// # C++ equivalent
    /// `void whisper_reset_timings(struct whisper_context * ctx)`
    pub fn reset_timings(&self) {
        self.ctx.reset_timings()
    }

    // task tokens
    /// Get the ID of the translate task token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_translate ()`
    pub fn token_translate(&self) -> WhisperTokenId {
        self.ctx.token_translate()
    }

    /// Get the ID of the transcribe task token.
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_token_transcribe()`
    pub fn token_transcribe(&self) -> WhisperTokenId {
        self.ctx.token_transcribe()
    }

    // we don't implement `whisper_init()` here since i have zero clue what `whisper_model_loader` does

    /// Create a new state object, ready for use.
    ///
    /// # Returns
    /// Ok(WhisperState) on success, Err(WhisperError) on failure.
    ///
    /// # C++ equivalent
    /// `struct whisper_state * whisper_init_state(struct whisper_context * ctx);`
    pub fn create_state(&self) -> Result<WhisperState, WhisperError> {
        let state = unsafe { whisper_rs_sys::whisper_init_state(self.ctx.ctx) };
        if state.is_null() {
            Err(WhisperError::InitError)
        } else {
            // SAFETY: this is known to be a valid pointer to a `whisper_state` struct
            Ok(unsafe { WhisperState::new(self.ctx.clone(), state) })
        }
    }

    // =========================================================================
    // Parallel processing
    // =========================================================================

    /// Run the entire model with parallel processing.
    ///
    /// Splits the input audio into chunks and processes each chunk in parallel
    /// using multiple processors. Results are stored in the context's default state.
    ///
    /// # Important
    /// **This method requires a context created with [`new_with_params_and_state`] or
    /// [`new_from_buffer_with_params_and_state`].** Using a context created with
    /// `new_with_params` (without state) will result in undefined behavior (likely a crash).
    ///
    /// # Arguments
    /// * `params` - Parameters for the transcription.
    /// * `data` - Raw PCM audio data (32-bit float, 16kHz, mono).
    /// * `n_processors` - Number of parallel processors to use.
    ///
    /// # Returns
    /// `Ok(c_int)` on success (returns 0), `Err(WhisperError)` on failure.
    ///
    /// # Notes
    /// - **Not thread-safe** if called in parallel on the same context.
    /// - Accuracy may be slightly worse at chunk boundaries.
    /// - Use `full_n_segments()`, `full_get_segment_text()`, etc. on this context
    ///   (not on a state) to retrieve results.
    ///
    /// # Example
    /// ```no_run
    /// use whisper_rs::{WhisperContext, WhisperContextParameters, FullParams, SamplingStrategy};
    ///
    /// // Must use new_with_params_and_state for full_parallel
    /// let ctx = WhisperContext::new_with_params_and_state(
    ///     "model.bin",
    ///     WhisperContextParameters::default()
    /// ).unwrap();
    ///
    /// let params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    /// let audio: Vec<f32> = vec![]; // your audio samples
    ///
    /// ctx.full_parallel(params, &audio, 4).unwrap();
    ///
    /// // Get results from context (not from a state)
    /// for i in 0..ctx.full_n_segments() {
    ///     println!("{}", ctx.full_get_segment_text(i).unwrap());
    /// }
    /// ```
    ///
    /// # C++ equivalent
    /// `int whisper_full_parallel(struct whisper_context * ctx, struct whisper_full_params params, const float * samples, int n_samples, int n_processors)`
    ///
    /// [`new_with_params_and_state`]: WhisperContext::new_with_params_and_state
    /// [`new_from_buffer_with_params_and_state`]: WhisperContext::new_from_buffer_with_params_and_state
    pub fn full_parallel(
        &self,
        params: FullParams,
        data: &[f32],
        n_processors: c_int,
    ) -> Result<c_int, WhisperError> {
        if data.is_empty() {
            return Err(WhisperError::NoSamples);
        }
        if n_processors < 1 {
            return Err(WhisperError::InvalidThreadCount);
        }

        let ret = unsafe {
            whisper_rs_sys::whisper_full_parallel(
                self.ctx.ctx,
                params.fp,
                data.as_ptr(),
                data.len() as c_int,
                n_processors,
            )
        };

        if ret == -1 {
            Err(WhisperError::UnableToCalculateSpectrogram)
        } else if ret == 7 {
            Err(WhisperError::FailedToEncode)
        } else if ret == 8 {
            Err(WhisperError::FailedToDecode)
        } else if ret == 0 {
            Ok(ret)
        } else {
            Err(WhisperError::GenericError(ret))
        }
    }

    // =========================================================================
    // Result accessors for default state (used after full_parallel)
    // =========================================================================

    /// Number of generated text segments.
    /// A segment can be a few words, a sentence, or even a paragraph.
    ///
    /// Use this after calling `full_parallel()` to get results from the default state.
    ///
    /// # C++ equivalent
    /// `int whisper_full_n_segments(struct whisper_context * ctx)`
    #[inline]
    pub fn full_n_segments(&self) -> c_int {
        unsafe { whisper_rs_sys::whisper_full_n_segments(self.ctx.ctx) }
    }

    /// Language ID associated with the context's default state.
    ///
    /// # C++ equivalent
    /// `int whisper_full_lang_id(struct whisper_context * ctx)`
    #[inline]
    pub fn full_lang_id(&self) -> c_int {
        unsafe { whisper_rs_sys::whisper_full_lang_id(self.ctx.ctx) }
    }

    /// Get the start time of the specified segment in centiseconds.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    ///
    /// # C++ equivalent
    /// `int64_t whisper_full_get_segment_t0(struct whisper_context * ctx, int i_segment)`
    #[inline]
    pub fn full_get_segment_t0(&self, segment: c_int) -> i64 {
        unsafe { whisper_rs_sys::whisper_full_get_segment_t0(self.ctx.ctx, segment) }
    }

    /// Get the end time of the specified segment in centiseconds.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    ///
    /// # C++ equivalent
    /// `int64_t whisper_full_get_segment_t1(struct whisper_context * ctx, int i_segment)`
    #[inline]
    pub fn full_get_segment_t1(&self, segment: c_int) -> i64 {
        unsafe { whisper_rs_sys::whisper_full_get_segment_t1(self.ctx.ctx, segment) }
    }

    /// Get whether the next segment is predicted as a speaker turn.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    ///
    /// # C++ equivalent
    /// `bool whisper_full_get_segment_speaker_turn_next(struct whisper_context * ctx, int i_segment)`
    #[inline]
    pub fn full_get_segment_speaker_turn_next(&self, segment: c_int) -> bool {
        unsafe { whisper_rs_sys::whisper_full_get_segment_speaker_turn_next(self.ctx.ctx, segment) }
    }

    fn full_get_segment_raw(&self, segment: c_int) -> Result<&CStr, WhisperError> {
        let ret =
            unsafe { whisper_rs_sys::whisper_full_get_segment_text(self.ctx.ctx, segment) };
        if ret.is_null() {
            return Err(WhisperError::NullPointer);
        }
        unsafe { Ok(CStr::from_ptr(ret)) }
    }

    /// Get the raw bytes of the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    ///
    /// # Returns
    /// `Ok(Vec<u8>)` on success, `Err(WhisperError::NullPointer)` on failure.
    ///
    /// # C++ equivalent
    /// `const char * whisper_full_get_segment_text(struct whisper_context * ctx, int i_segment)`
    pub fn full_get_segment_bytes(&self, segment: c_int) -> Result<Vec<u8>, WhisperError> {
        Ok(self.full_get_segment_raw(segment)?.to_bytes().to_vec())
    }

    /// Get the text of the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    ///
    /// # Returns
    /// `Ok(String)` on success with UTF-8 validated string,
    /// `Err(WhisperError)` on failure (`NullPointer` or `InvalidUtf8`).
    ///
    /// # C++ equivalent
    /// `const char * whisper_full_get_segment_text(struct whisper_context * ctx, int i_segment)`
    pub fn full_get_segment_text(&self, segment: c_int) -> Result<String, WhisperError> {
        Ok(self.full_get_segment_raw(segment)?.to_str()?.to_string())
    }

    /// Get the text of the specified segment, replacing invalid UTF-8 with the replacement character.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    ///
    /// # Returns
    /// `Ok(String)` on success, `Err(WhisperError::NullPointer)` on failure.
    ///
    /// # C++ equivalent
    /// `const char * whisper_full_get_segment_text(struct whisper_context * ctx, int i_segment)`
    pub fn full_get_segment_text_lossy(&self, segment: c_int) -> Result<String, WhisperError> {
        Ok(self
            .full_get_segment_raw(segment)?
            .to_string_lossy()
            .to_string())
    }

    /// Get number of tokens in the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    ///
    /// # C++ equivalent
    /// `int whisper_full_n_tokens(struct whisper_context * ctx, int i_segment)`
    #[inline]
    pub fn full_n_tokens(&self, segment: c_int) -> c_int {
        unsafe { whisper_rs_sys::whisper_full_n_tokens(self.ctx.ctx, segment) }
    }

    fn full_get_token_raw(&self, segment: c_int, token: c_int) -> Result<&CStr, WhisperError> {
        let ret = unsafe {
            whisper_rs_sys::whisper_full_get_token_text(self.ctx.ctx, segment, token)
        };
        if ret.is_null() {
            return Err(WhisperError::NullPointer);
        }
        unsafe { Ok(CStr::from_ptr(ret)) }
    }

    /// Get the raw token bytes of the specified token in the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    /// * `token` - Token index (0-based).
    ///
    /// # Returns
    /// `Ok(Vec<u8>)` on success, `Err(WhisperError::NullPointer)` on failure.
    ///
    /// # C++ equivalent
    /// `const char * whisper_full_get_token_text(struct whisper_context * ctx, int i_segment, int i_token)`
    pub fn full_get_token_bytes(
        &self,
        segment: c_int,
        token: c_int,
    ) -> Result<Vec<u8>, WhisperError> {
        Ok(self.full_get_token_raw(segment, token)?.to_bytes().to_vec())
    }

    /// Get the token text of the specified token in the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    /// * `token` - Token index (0-based).
    ///
    /// # Returns
    /// `Ok(String)` on success with UTF-8 validated string,
    /// `Err(WhisperError)` on failure (`NullPointer` or `InvalidUtf8`).
    ///
    /// # C++ equivalent
    /// `const char * whisper_full_get_token_text(struct whisper_context * ctx, int i_segment, int i_token)`
    pub fn full_get_token_text(
        &self,
        segment: c_int,
        token: c_int,
    ) -> Result<String, WhisperError> {
        Ok(self
            .full_get_token_raw(segment, token)?
            .to_str()?
            .to_string())
    }

    /// Get the token text of the specified token in the specified segment,
    /// replacing invalid UTF-8 with the replacement character.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    /// * `token` - Token index (0-based).
    ///
    /// # Returns
    /// `Ok(String)` on success, `Err(WhisperError::NullPointer)` on failure.
    ///
    /// # C++ equivalent
    /// `const char * whisper_full_get_token_text(struct whisper_context * ctx, int i_segment, int i_token)`
    pub fn full_get_token_text_lossy(
        &self,
        segment: c_int,
        token: c_int,
    ) -> Result<String, WhisperError> {
        Ok(self
            .full_get_token_raw(segment, token)?
            .to_string_lossy()
            .to_string())
    }

    /// Get the token ID of the specified token in the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    /// * `token` - Token index (0-based).
    ///
    /// # C++ equivalent
    /// `whisper_token whisper_full_get_token_id(struct whisper_context * ctx, int i_segment, int i_token)`
    #[inline]
    pub fn full_get_token_id(&self, segment: c_int, token: c_int) -> WhisperTokenId {
        unsafe { whisper_rs_sys::whisper_full_get_token_id(self.ctx.ctx, segment, token) }
    }

    /// Get token data for the specified token in the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    /// * `token` - Token index (0-based).
    ///
    /// # C++ equivalent
    /// `whisper_token_data whisper_full_get_token_data(struct whisper_context * ctx, int i_segment, int i_token)`
    #[inline]
    pub fn full_get_token_data(&self, segment: c_int, token: c_int) -> WhisperTokenData {
        unsafe { whisper_rs_sys::whisper_full_get_token_data(self.ctx.ctx, segment, token) }
    }

    /// Get the probability of the specified token in the specified segment.
    ///
    /// # Arguments
    /// * `segment` - Segment index (0-based).
    /// * `token` - Token index (0-based).
    ///
    /// # C++ equivalent
    /// `float whisper_full_get_token_p(struct whisper_context * ctx, int i_segment, int i_token)`
    #[inline]
    pub fn full_get_token_prob(&self, segment: c_int, token: c_int) -> f32 {
        unsafe { whisper_rs_sys::whisper_full_get_token_p(self.ctx.ctx, segment, token) }
    }
}

#[cfg(test)]
#[cfg(feature = "test-with-tiny-model")]
mod test_parallel {
    use super::*;
    use crate::{FullParams, SamplingStrategy, WhisperContextParameters};

    const MODEL_PATH: &str = "./sys/whisper.cpp/models/ggml-tiny.en.bin";
    const AUDIO_PATH: &str = "./sys/whisper.cpp/samples/jfk.wav";

    fn load_test_audio() -> Vec<f32> {
        let reader = hound::WavReader::open(AUDIO_PATH)
            .expect("failed to open jfk.wav - run from repo root");
        let samples: Vec<i16> = reader
            .into_samples::<i16>()
            .map(|s| s.expect("failed to read sample"))
            .collect();

        // Convert to f32
        let mut float_samples = vec![0.0f32; samples.len()];
        crate::convert_integer_to_float_audio(&samples, &mut float_samples)
            .expect("failed to convert audio");
        float_samples
    }

    #[test]
    fn test_full_parallel() {
        // Must use new_with_params_and_state for full_parallel
        let ctx = WhisperContext::new_with_params_and_state(MODEL_PATH, WhisperContextParameters::default())
            .expect("failed to load model - download with: ./sys/whisper.cpp/models/download-ggml-model.sh tiny.en");

        let samples = load_test_audio();
        let params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

        // Run with 2 processors
        ctx.full_parallel(params, &samples, 2)
            .expect("failed to run parallel transcription");

        let n_segments = ctx.full_n_segments();
        assert!(n_segments > 0, "expected at least one segment");

        // Verify we can read results
        for i in 0..n_segments {
            let t0 = ctx.full_get_segment_t0(i);
            let t1 = ctx.full_get_segment_t1(i);
            assert!(t1 >= t0, "end time should be >= start time");

            let text = ctx
                .full_get_segment_text(i)
                .expect("failed to get segment text");
            assert!(!text.is_empty(), "segment text should not be empty");
        }
    }

    #[test]
    fn test_full_parallel_empty_samples() {
        // Must use new_with_params_and_state for full_parallel
        let ctx = WhisperContext::new_with_params_and_state(MODEL_PATH, WhisperContextParameters::default())
            .expect("failed to load model");

        let params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        let result = ctx.full_parallel(params, &[], 2);

        assert!(
            matches!(result, Err(crate::WhisperError::NoSamples)),
            "expected NoSamples error for empty input"
        );
    }

    #[test]
    fn test_full_parallel_invalid_processors() {
        // Must use new_with_params_and_state for full_parallel
        let ctx = WhisperContext::new_with_params_and_state(MODEL_PATH, WhisperContextParameters::default())
            .expect("failed to load model");

        let samples = load_test_audio();
        let params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        let result = ctx.full_parallel(params, &samples, 0);

        assert!(
            matches!(result, Err(crate::WhisperError::InvalidThreadCount)),
            "expected InvalidThreadCount error for 0 processors"
        );
    }
}
