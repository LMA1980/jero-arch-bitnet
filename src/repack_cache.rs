//! Load-time `128-byte` `8x16` `i8` tile repacking, cached `SubLN` norm vectors,
//! compact tied `token_embd` / LM-head storage, and Llama-3 `128k` stop-token contract checks
//! for [`BitNetRecipe`].

use crate::recipe::BitNetRecipe;
use jero_core::{
    ExecutionContext, GgufArray, GgufFile, GgufValue, K3Error, ModelWeights, QuantType,
    ScratchScope, ScratchWorkspace, TensorView,
};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};

#[cfg(not(miri))]
use rayon::prelude::*;

#[cfg(feature = "with-kernels")]
pub use jero_kernels_rvv::Aligned128;

#[cfg(feature = "with-kernels")]
use jero_kernels_rvv::{
    QuantizedActQ8View, RepackedWeight,
    ime::{unpack_tq1_0_block_i8, unpack_tq2_0_block_i8},
    quant::{read_i2_s_trailer_scale, unpack_i2_s_block_i8},
};

#[cfg(feature = "with-kernels")]
pub(crate) use jero_kernels_rvv::ime::{TILE_C, TILE_K, TILE_M, TILE_N};

#[cfg(not(feature = "with-kernels"))]
pub(crate) const TILE_M: usize = 8;
#[cfg(not(feature = "with-kernels"))]
/// Logical N rows per `8x16` weight tile.
pub const TILE_N: usize = 8;
#[cfg(not(feature = "with-kernels"))]
/// Logical K depth per `8x16` tile chunk.
pub const TILE_K: usize = 16;
#[cfg(not(feature = "with-kernels"))]
/// Accumulator tile elements (`8 x 8 = 64` `i32` slots).
pub const TILE_C: usize = 8 * TILE_N;

/// Byte alignment enforced on all repacked weight and compact embedding payloads.
pub const WEIGHT_TILE_ALIGNMENT_BYTES: usize = 128;

/// Byte size of one `8 x 16` `i8` weight tile.
pub const TILE_BYTES: usize = 128;

/// Default element limit above which `F16`/`BF16` tables stay compact `16-bit` (`0` = always compact).
pub const DEFAULT_DENSE_F32_MAX_ELEMENTS: usize = 0;

/// Default upper bound on cached repacked weights (`24 GiB`, inside a `28 GiB` memlock budget).
pub const DEFAULT_MAX_REPACK_CACHE_BYTES: usize = 24 * 1024 * 1024 * 1024;

/// Canonical Llama-3 / `BitNet-b1.58-2B-4T` vocabulary size (`128,256`).
pub const LLAMA3_BITNET_VOCAB_SIZE: usize = 128_256;

/// Canonical Llama-3 `<|eot_id|>` token identifier (`128009`).
pub const LLAMA3_EOT_TOKEN_ID: u32 = 128_009;

/// Canonical Llama-3 `<|end_of_text|>` token identifier (`128001`).
pub const LLAMA3_END_OF_TEXT_TOKEN_ID: u32 = 128_001;

#[cfg(not(feature = "with-kernels"))]
/// `128-byte`-aligned tile / row block when `with-kernels` is disabled.
#[repr(C, align(128))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Aligned128(pub [u8; 128]);

#[cfg(not(feature = "with-kernels"))]
impl Aligned128 {
    /// Zero-initialized `128-byte` aligned block.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self([0_u8; 128])
    }

    /// Reinterprets `Aligned128` blocks as signed `i8` tile bytes.
    #[must_use]
    pub fn slice_as_i8(buf: &[Self]) -> &[i8] {
        // SAFETY: `i8` has alignment 1, size 1, and every bit pattern is valid.
        unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<i8>(), buf.len() * 128) }
    }

    /// Mutable signed `i8` view over `Aligned128` blocks.
    #[must_use]
    pub fn slice_as_i8_mut(buf: &mut [Self]) -> &mut [i8] {
        // SAFETY: `i8` has alignment 1, size 1, and every bit pattern is valid.
        unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<i8>(), buf.len() * 128) }
    }

    /// Interprets `Aligned128` blocks as native-endian `u16` half elements.
    #[must_use]
    pub fn slice_as_u16(buf: &[Self]) -> &[u16] {
        // SAFETY: `Aligned128` is 128-byte aligned (>= align_of::<u16>()) and size 128 = 64 * 2.
        unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u16>(), buf.len() * 64) }
    }

    /// Mutable native-endian `u16` view over `Aligned128` blocks.
    #[must_use]
    pub fn slice_as_u16_mut(buf: &mut [Self]) -> &mut [u16] {
        // SAFETY: `Aligned128` is 128-byte aligned (>= align_of::<u16>()) and size 128 = 64 * 2.
        unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u16>(), buf.len() * 64) }
    }

    /// Interprets `Aligned128` blocks as native-endian `f32` elements.
    #[must_use]
    pub fn slice_as_f32(buf: &[Self]) -> &[f32] {
        // SAFETY: `Aligned128` is 128-byte aligned (>= align_of::<f32>()) and size 128 = 32 * 4.
        unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<f32>(), buf.len() * 32) }
    }

    /// Mutable native-endian `f32` view over `Aligned128` blocks.
    #[must_use]
    pub fn slice_as_f32_mut(buf: &mut [Self]) -> &mut [f32] {
        // SAFETY: `Aligned128` is 128-byte aligned (>= align_of::<f32>()) and size 128 = 32 * 4.
        unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<f32>(), buf.len() * 32) }
    }
}

const fn assert_aligned128_layout() {
    assert!(size_of::<Aligned128>() == WEIGHT_TILE_ALIGNMENT_BYTES);
    assert!(align_of::<Aligned128>() == WEIGHT_TILE_ALIGNMENT_BYTES);
}
const _: () = assert_aligned128_layout();

/// Global singleton cache backing default [`jero_core::ArchRecipe`] calls.
static GLOBAL_BITNET_CACHE: Mutex<Option<BitNetModelCache>> = Mutex::new(None);
/// Fast-path lock-free flag avoiding global mutex/HashMap initialization until preloaded.
static GLOBAL_CACHE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// ABA-safe identity descriptor for a backing [`TensorView`] buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorIdentity {
    /// Backing slice base address (`*const u8::addr()`).
    pub data_ptr: usize,
    /// Backing slice length in bytes.
    pub byte_len: usize,
    /// Tensor quantization format.
    pub quant: QuantType,
    /// Number of logical dimensions (`shape.len()`).
    pub ndims: usize,
    /// Up to 4 leading dimension sizes.
    pub shape: [usize; 4],
    /// Fast `FNV-1a` content fingerprint guarding against in-place mutation or heap reuse.
    pub fingerprint64: u64,
}

impl TensorIdentity {
    /// Builds an ABA-safe identity from a borrowed [`TensorView`].
    #[must_use]
    pub fn from_view(view: &TensorView<'_>) -> Self {
        let bytes = view.as_bytes();
        let src_shape = view.shape();
        let mut shape = [0_usize; 4];
        for (dst, &s) in shape.iter_mut().zip(src_shape) {
            *dst = s;
        }
        Self {
            data_ptr: bytes.as_ptr().addr(),
            byte_len: bytes.len(),
            quant: view.quant(),
            ndims: src_shape.len(),
            shape,
            fingerprint64: fnv1a_tensor_fingerprint(bytes, view.quant(), src_shape),
        }
    }
}

#[inline]
fn fnv1a_mix_bytes(mut hash: u64, bytes: &[u8]) -> u64 {
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn fnv1a_tensor_fingerprint(bytes: &[u8], quant: QuantType, shape: &[usize]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    hash = fnv1a_mix_bytes(hash, &(quant as u32).to_le_bytes());
    hash = fnv1a_mix_bytes(hash, &bytes.len().to_le_bytes());
    for &dim in shape {
        hash = fnv1a_mix_bytes(hash, &dim.to_le_bytes());
    }

    // Hash full content for small buffers (all 1D SubLN norms and compact unit tensors),
    // and sample head, tail, and evenly spaced interior windows for large weight matrices.
    if bytes.len() <= 4096 {
        return fnv1a_mix_bytes(hash, bytes);
    }

    let head = bytes.len().min(64);
    hash = fnv1a_mix_bytes(hash, &bytes[..head]);
    if bytes.len() > 64 {
        let tail_start = bytes.len() - 64;
        hash = fnv1a_mix_bytes(hash, &bytes[tail_start..]);
    }
    let span = bytes.len() - 16;
    let step = (span / 16).max(1);
    for idx in 0..16_usize {
        let off = idx.saturating_mul(step).min(span);
        hash = fnv1a_mix_bytes(hash, &bytes[off..off + 16]);
    }
    hash
}

/// Telemetry counters recorded by [`BitNetModelCache`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BitNetCacheStats {
    /// Number of times `SubLN` / norm `f32` vectors were decoded from raw GGUF storage.
    pub norm_decodes: u64,
    /// Number of cache hits for decoded `SubLN` / norm `f32` vectors.
    pub norm_hits: u64,
    /// Number of times `BitLinear` projection matrices were repacked into `8x16` `i8` tiles.
    pub weight_repacks: u64,
    /// Number of cache hits reusing pre-repacked `BitLinear` `8x16` `i8` tiles.
    pub weight_hits: u64,
    /// Number of times a compact `token_embd` / LM-head matrix was built or cached.
    pub lm_head_repacks: u64,
    /// Number of cache hits for compact `token_embd` / LM-head storage.
    pub lm_head_hits: u64,
    /// Total quantized weight blocks unpacked during repacking (zero incremental calls during infer).
    pub unpack_block_calls: u64,
    /// Number of full cache invalidations triggered by model anchor changes.
    pub model_invalidations: u64,
    /// Number of matrices kept on streaming fallback because caching exceeded `max_cache_bytes`.
    pub budget_skips: u64,
    /// Total resident cache bytes tracked inside this [`BitNetModelCache`].
    pub resident_bytes: usize,
}

/// Tokenizer vocabulary and Llama-3 `<|eot_id|>` / `<|end_of_text|>` boundary contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitNetVocabContract {
    /// Expected model vocabulary size (`vocab_size > 0`).
    pub vocab_size: usize,
    /// `tokenizer.ggml.eos_token_id`, if present.
    pub eos_token_id: Option<u32>,
    /// `tokenizer.ggml.eot_token_id`, if present.
    pub eot_token_id: Option<u32>,
    /// Index of `"<|end_of_text|>"` (or `"<|endoftext|>"`) in `tokenizer.ggml.tokens`, if present.
    pub end_of_text_token_id: Option<u32>,
    /// Index of `"<|eot_id|>"` in `tokenizer.ggml.tokens`, if present.
    pub eot_piece_token_id: Option<u32>,
    /// Number of entries in `tokenizer.ggml.tokens`, if present.
    pub token_list_len: Option<usize>,
    /// `true` when `vocab_size == 128_256` (`LLAMA3_BITNET_VOCAB_SIZE`).
    pub is_llama3_128k: bool,
}

impl BitNetVocabContract {
    /// Parses and validates vocabulary bounds and stop tokens from GGUF metadata.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `expected_vocab_size == 0`, any stop token ID
    /// falls outside `0..expected_vocab_size`, `tokenizer.ggml.tokens` length mismatches
    /// `expected_vocab_size`, or `<|eot_id|>` disagrees with `tokenizer.ggml.eot_token_id`.
    pub fn from_gguf(gguf: &GgufFile<'_>, expected_vocab_size: usize) -> Result<Self, K3Error> {
        let arch = gguf.architecture();
        if expected_vocab_size == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "expected vocab_size must be positive".to_owned(),
            });
        }

        let parsed_eos = gguf
            .metadata_value("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u32);
        let parsed_eot = gguf
            .metadata_value("tokenizer.ggml.eot_token_id")
            .and_then(GgufValue::as_u32);

        validate_token_in_vocab(
            "tokenizer.ggml.eos_token_id",
            parsed_eos,
            expected_vocab_size,
            arch,
        )?;
        validate_token_in_vocab(
            "tokenizer.ggml.eot_token_id",
            parsed_eot,
            expected_vocab_size,
            arch,
        )?;

        let mut token_list_len = None;
        let mut eot_piece_token_id = None;
        let mut end_of_text_token_id = None;

        if let Some(GgufValue::Array(GgufArray::String(tokens))) =
            gguf.metadata_value("tokenizer.ggml.tokens")
        {
            token_list_len = Some(tokens.len());
            if tokens.len() != expected_vocab_size {
                return Err(K3Error::CapabilityMismatch {
                    architecture: arch.to_owned(),
                    reason: format!(
                        "tokenizer.ggml.tokens length {} does not match expected vocab_size {expected_vocab_size}",
                        tokens.len()
                    ),
                });
            }

            // In Llama-3 128k GGUFs, special control tokens live at 128_000..128_256; scan that tail
            // first before scanning earlier slots.
            let tail_start = if tokens.len() >= 128_000 { 128_000 } else { 0 };
            for (rel_idx, &tok) in tokens[tail_start..].iter().enumerate() {
                let idx = u32::try_from(tail_start + rel_idx).ok();
                if tok == "<|eot_id|>" && eot_piece_token_id.is_none() {
                    eot_piece_token_id = idx;
                } else if (tok == "<|end_of_text|>" || tok == "<|endoftext|>")
                    && end_of_text_token_id.is_none()
                {
                    end_of_text_token_id = idx;
                }
            }
            if tail_start > 0 && (eot_piece_token_id.is_none() || end_of_text_token_id.is_none()) {
                for (abs_idx, &tok) in tokens[..tail_start].iter().enumerate() {
                    let idx = u32::try_from(abs_idx).ok();
                    if tok == "<|eot_id|>" && eot_piece_token_id.is_none() {
                        eot_piece_token_id = idx;
                    } else if (tok == "<|end_of_text|>" || tok == "<|endoftext|>")
                        && end_of_text_token_id.is_none()
                    {
                        end_of_text_token_id = idx;
                    }
                    if eot_piece_token_id.is_some() && end_of_text_token_id.is_some() {
                        break;
                    }
                }
            }
        }

        if let (Some(explicit_eot), Some(piece_eot)) = (parsed_eot, eot_piece_token_id)
            && explicit_eot != piece_eot
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!(
                    "tokenizer.ggml.eot_token_id ({explicit_eot}) disagrees with '<|eot_id|>' index ({piece_eot})"
                ),
            });
        }

        Ok(Self {
            vocab_size: expected_vocab_size,
            eos_token_id: parsed_eos,
            eot_token_id: parsed_eot,
            end_of_text_token_id,
            eot_piece_token_id,
            token_list_len,
            is_llama3_128k: expected_vocab_size == LLAMA3_BITNET_VOCAB_SIZE,
        })
    }

    /// Asserts that Llama-3 `128,256`-vocab `<|eot_id|>` (`128009`) and `<|end_of_text|>` stops
    /// match canonical IDs inside `0..128_256`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `vocab_size != 128_256`, no canonical `<|eot_id|>`
    /// stop matches `128009`, or any declared stop ID lies outside `0..vocab_size`.
    pub fn expect_llama3_128k_stops(&self) -> Result<(), K3Error> {
        if self.vocab_size != LLAMA3_BITNET_VOCAB_SIZE {
            return Err(K3Error::CapabilityMismatch {
                architecture: "bitnet".to_owned(),
                reason: format!(
                    "expected Llama-3 vocab_size {LLAMA3_BITNET_VOCAB_SIZE}, got {}",
                    self.vocab_size
                ),
            });
        }
        let resolved_eot = self.eot_piece_token_id.or(self.eot_token_id);
        if resolved_eot != Some(LLAMA3_EOT_TOKEN_ID) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "bitnet".to_owned(),
                reason: format!(
                    "expected Llama-3 '<|eot_id|>' stop at token {LLAMA3_EOT_TOKEN_ID}, found {resolved_eot:?}"
                ),
            });
        }
        if let Some(eos) = self.eos_token_id
            && usize::try_from(eos).is_ok_and(|id| id >= self.vocab_size)
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "bitnet".to_owned(),
                reason: format!(
                    "eos_token_id {eos} out of bounds for vocab {}",
                    self.vocab_size
                ),
            });
        }
        Ok(())
    }

    /// Validates whether `token_id` is in `0..self.vocab_size` and returns `true` when it is a
    /// configured stop token (`eos_token_id`, `eot_token_id`, `<|eot_id|>`, or `<|end_of_text|>`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `token_id >= self.vocab_size`.
    pub fn validate_stop_token(&self, token_id: u32) -> Result<bool, K3Error> {
        let idx = usize::try_from(token_id).map_err(|_| K3Error::TensorBoundsError {
            tensor_name: "vocab_contract".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: self.vocab_size,
            reason: format!("token_id {token_id} exceeds usize"),
        })?;
        if idx >= self.vocab_size {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "vocab_contract".to_owned(),
                offset: idx,
                byte_len: 0,
                buffer_len: self.vocab_size,
                reason: format!(
                    "token_id {token_id} is out of bounds for vocab_size {}",
                    self.vocab_size
                ),
            });
        }
        Ok(self.eos_token_id == Some(token_id)
            || self.eot_token_id == Some(token_id)
            || self.end_of_text_token_id == Some(token_id)
            || self.eot_piece_token_id == Some(token_id))
    }

    /// Verifies that `token_embd.weight` (and optional `output.weight`) row counts match `self.vocab_size`
    /// and column width matches `hidden_dim`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if tensor shapes or sizes are inconsistent.
    pub fn validate_weights(
        &self,
        weights: &dyn ModelWeights,
        hidden_dim: usize,
    ) -> Result<(), K3Error> {
        if weights.tensor_count() == 0 {
            return Ok(());
        }
        for (name, required) in [("token_embd.weight", true), ("output.weight", false)] {
            if !weights.contains_tensor(name) {
                if required {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: name.to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: 0,
                        reason: format!(
                            "required tensor '{name}' missing during vocab contract check"
                        ),
                    });
                }
                continue;
            }
            let view = weights.tensor(name)?;
            let total_rows = BitNetRecipe::matrix_row_col_dims(&view, hidden_dim, self.vocab_size)?;
            if total_rows != self.vocab_size {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: view.offset(),
                    byte_len: view.byte_len(),
                    buffer_len: view.as_bytes().len(),
                    reason: format!(
                        "tensor '{name}' row count {total_rows} does not match vocab_size {}",
                        self.vocab_size
                    ),
                });
            }
        }
        Ok(())
    }
}

fn validate_token_in_vocab(
    key: &str,
    token_id: Option<u32>,
    vocab_size: usize,
    arch: &str,
) -> Result<(), K3Error> {
    if let Some(id) = token_id {
        let valid = usize::try_from(id).is_ok_and(|idx| idx < vocab_size);
        if !valid {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{key} ({id}) exceeds expected vocab_size ({vocab_size})"),
            });
        }
    }
    Ok(())
}

/// Returns the default decode worker partition count for host/target execution (`1..=8`).
///
/// Honors `BITNET_DECODE_WORKERS` when set to `1..=64`; returns `1` under Miri.
#[must_use]
pub fn default_decode_workers() -> usize {
    #[cfg(miri)]
    {
        1
    }
    #[cfg(not(miri))]
    {
        if let Some(raw) = std::env::var_os("BITNET_DECODE_WORKERS")
            && let Ok(text) = raw.into_string()
            && let Ok(parsed) = text.trim().parse::<usize>()
        {
            return parsed.clamp(1, 64);
        }
        if let Some(raw) = std::env::var_os("RAYON_NUM_THREADS")
            && let Ok(text) = raw.into_string()
            && let Ok(parsed) = text.trim().parse::<usize>()
            && parsed >= 1
        {
            return parsed.clamp(1, 64);
        }
        thread::available_parallelism()
            .map_or(1, usize::from)
            .clamp(1, 8)
    }
}

#[derive(Clone, Copy)]
struct SendOpPtr(*const ());

// SAFETY: Only constructed inside `DecodeWorkerPool::par_for_each_rows` pointing to a stack-pinned
// `F: Sync` closure while the caller blocks via `CompletionGuard` until all workers complete.
unsafe impl Send for SendOpPtr {}
// SAFETY: Shared only as `&F` where `F: Sync` for the scoped lifetime of a single dispatch.
unsafe impl Sync for SendOpPtr {}

#[derive(Clone, Copy)]
struct PartitionTask {
    row_offset: usize,
    out_ptr: NonNull<f32>,
    out_len: usize,
}

// SAFETY: Each `PartitionTask` targets a mutually disjoint mutable sub-slice created via
// `slice::split_at_mut`, and the caller reclaims `output` only after `pending == 0`.
unsafe impl Send for PartitionTask {}

type WorkerThunk = unsafe fn(*const (), usize, NonNull<f32>, usize) -> Result<(), K3Error>;

struct PoolState {
    generation: u64,
    shutdown: bool,
    pending: usize,
    next_task: usize,
    op_ptr: SendOpPtr,
    thunk: Option<WorkerThunk>,
    tasks: Vec<PartitionTask>,
    first_error: Option<K3Error>,
    panicked: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct CompletionGuard<'a> {
    shared: &'a PoolShared,
}

impl Drop for CompletionGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while guard.pending > 0 {
            guard = self
                .shared
                .done_cv
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Reusable zero-allocation worker pool for deterministic row-parallel `M = 1` GEMV dispatch.
pub struct DecodeWorkerPool {
    workers: usize,
    shared: Option<Arc<PoolShared>>,
    handles: Vec<JoinHandle<()>>,
}

impl core::fmt::Debug for DecodeWorkerPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DecodeWorkerPool")
            .field("workers", &self.workers)
            .finish_non_exhaustive()
    }
}

impl DecodeWorkerPool {
    /// Creates a zero-overhead single-threaded partition dispatcher (spawns no OS threads).
    #[must_use]
    pub const fn single() -> Self {
        Self {
            workers: 1,
            shared: None,
            handles: Vec::new(),
        }
    }

    /// Creates a reusable row-parallel dispatcher with `workers.clamp(1, 64)` partitions.
    ///
    /// Persistent helper threads (`workers - 1`) are spawned once up front so subsequent GEMV calls
    /// run without heap allocation or thread-spawn overhead.
    #[must_use]
    pub fn new(workers: usize) -> Self {
        let workers = workers.clamp(1, 64);
        if workers == 1 {
            return Self::single();
        }
        let bg_count = workers - 1;
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                shutdown: false,
                pending: 0,
                next_task: 0,
                op_ptr: SendOpPtr(core::ptr::null()),
                thunk: None,
                tasks: Vec::with_capacity(bg_count),
                first_error: None,
                panicked: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(bg_count);
        for worker_idx in 0..bg_count {
            let shared_ref = Arc::clone(&shared);
            let Ok(handle) = thread::Builder::new()
                .name(format!("bitnet-gemv-{worker_idx}"))
                .spawn(move || Self::worker_loop(&shared_ref))
            else {
                // Fall back gracefully with however many threads launched cleanly.
                break;
            };
            handles.push(handle);
        }
        if handles.is_empty() {
            return Self::single();
        }
        Self {
            workers: handles.len() + 1,
            shared: Some(shared),
            handles,
        }
    }

    /// Configured number of row partitions (`>= 1`).
    #[must_use]
    pub const fn worker_count(&self) -> usize {
        self.workers
    }

    fn worker_loop(shared: &PoolShared) {
        let mut seen_gen = 0_u64;
        loop {
            let (task, op_ptr, thunk) = {
                let mut guard = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
                loop {
                    if guard.shutdown {
                        return;
                    }
                    if guard.generation != seen_gen && guard.next_task < guard.tasks.len() {
                        let task = guard.tasks[guard.next_task];
                        guard.next_task += 1;
                        let op_ptr = guard.op_ptr;
                        let thunk = guard.thunk;
                        break (task, op_ptr, thunk);
                    }
                    seen_gen = guard.generation;
                    guard = shared
                        .work_cv
                        .wait(guard)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            };

            let run_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if let Some(f) = thunk {
                    // SAFETY: `CompletionGuard` keeps the caller's stack frame and `output` slice
                    // alive until `pending` drops to `0`, and `task.out_ptr..+task.out_len` is a
                    // unique disjoint sub-slice created by `split_at_mut`.
                    unsafe { f(op_ptr.0, task.row_offset, task.out_ptr, task.out_len) }
                } else {
                    Ok(())
                }
            }));

            let mut guard = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            match run_res {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if guard.first_error.is_none() {
                        guard.first_error = Some(err);
                    }
                }
                Err(_) => {
                    guard.panicked = true;
                }
            }
            guard.pending = guard.pending.saturating_sub(1);
            if guard.pending == 0 {
                shared.done_cv.notify_all();
            }
        }
    }

    /// Executes `op(row_offset, out_chunk)` deterministically across up to [`Self::worker_count`]
    /// contiguous partitions aligned to `chunk_align` rows without allocating heap memory.
    ///
    /// # Errors
    ///
    /// Propagates the first [`K3Error`] returned by any partition or reports worker panic failure.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches row-parallel BitNet closures across M5 spin team, Rayon, and sequential fallback"
    )]
    pub fn par_for_each_rows<F>(
        &self,
        output: &mut [f32],
        chunk_align: usize,
        op: F,
    ) -> Result<(), K3Error>
    where
        F: Fn(usize, &mut [f32]) -> Result<(), K3Error> + Sync,
    {
        unsafe fn invoke<F>(
            op_ptr: *const (),
            row_offset: usize,
            out_ptr: NonNull<f32>,
            out_len: usize,
        ) -> Result<(), K3Error>
        where
            F: Fn(usize, &mut [f32]) -> Result<(), K3Error> + Sync,
        {
            // SAFETY: Caller keeps `&op` alive for the full duration of the dispatch and `out_ptr`
            // points exclusively to this worker's non-overlapping sub-slice of length `out_len`.
            let op_ref = unsafe { &*op_ptr.cast::<F>() };
            // SAFETY: Disjoint mutable sub-slice originally split via `slice::split_at_mut`.
            let slice = unsafe { core::slice::from_raw_parts_mut(out_ptr.as_ptr(), out_len) };
            op_ref(row_offset, slice)
        }

        if output.is_empty() {
            return Ok(());
        }
        let align = chunk_align.max(1);
        let total_chunks = output.len().div_ceil(align);
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if output.len() >= 128 && rayon::current_thread_index().is_some() {
            let r_threads = rayon::current_num_threads();
            if r_threads > 1 && total_chunks > 1 {
                use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
                let target_tiles = r_threads.saturating_mul(6).min(total_chunks);
                let tile_chunks = total_chunks.div_ceil(target_tiles).max(4);
                let tile_rows = tile_chunks.saturating_mul(align);
                let num_tiles = output.len().div_ceil(tile_rows);
                if num_tiles <= 1 {
                    return op(0, output);
                }
                let next_tile = AtomicUsize::new(0);
                let has_err = AtomicBool::new(false);
                let first_err: Mutex<Option<K3Error>> = Mutex::new(None);
                let out_addr = output.as_mut_ptr() as usize;
                let out_len = output.len();
                #[cfg(feature = "with-kernels")]
                {
                    let dispatched = jero_kernels_rvv::try_parallel_for_m5(num_tiles, |tile| {
                        if has_err.load(Ordering::Relaxed) {
                            return;
                        }
                        let row_start = tile * tile_rows;
                        let len = (out_len - row_start).min(tile_rows);
                        // SAFETY: Dynamic tile indices `[row_start..row_start + len]` are strictly
                        // disjoint within `output[..out_len]`, and `try_parallel_for_m5` joins all workers.
                        let slice = unsafe {
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(row_start),
                                len,
                            )
                        };
                        if let Err(err) = op(row_start, slice) {
                            has_err.store(true, Ordering::Release);
                            let mut guard =
                                first_err.lock().unwrap_or_else(PoisonError::into_inner);
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                        }
                    });
                    if dispatched {
                        if has_err.load(Ordering::Acquire)
                            && let Some(err) = first_err
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .take()
                        {
                            return Err(err);
                        }
                        return Ok(());
                    }
                }
                rayon::broadcast(|_| {
                    loop {
                        if has_err.load(Ordering::Relaxed) {
                            break;
                        }
                        let tile = next_tile.fetch_add(1, Ordering::Relaxed);
                        if tile >= num_tiles {
                            break;
                        }
                        let row_start = tile * tile_rows;
                        let len = (out_len - row_start).min(tile_rows);
                        // SAFETY: Dynamic tile indices `[row_start..row_start + len]` are strictly
                        // disjoint within `output[..out_len]`, and `broadcast` joins all workers.
                        let slice = unsafe {
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(row_start),
                                len,
                            )
                        };
                        if let Err(err) = op(row_start, slice) {
                            has_err.store(true, Ordering::Release);
                            let mut guard =
                                first_err.lock().unwrap_or_else(PoisonError::into_inner);
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                            break;
                        }
                    }
                });
                if has_err.load(Ordering::Acquire)
                    && let Some(err) = first_err
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .take()
                {
                    return Err(err);
                }
                return Ok(());
            }
            return op(0, output);
        }
        let parts = self.workers.min(total_chunks);
        let Some(shared) = &self.shared else {
            return op(0, output);
        };
        if parts <= 1 {
            return op(0, output);
        }

        let base_chunks = total_chunks / parts;
        let rem_chunks = total_chunks % parts;
        let head_chunks = base_chunks + usize::from(rem_chunks > 0);
        let head_len = (head_chunks * align).min(output.len());
        let (head_slice, mut rest) = output.split_at_mut(head_len);

        let bg_tasks = parts - 1;
        {
            let mut guard = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.tasks.clear();
            let mut cur_offset = head_len;
            for part_idx in 1..parts {
                let p_chunks = base_chunks + usize::from(part_idx < rem_chunks);
                let p_len = (p_chunks * align).min(rest.len());
                let (part_slice, next_rest) = rest.split_at_mut(p_len);
                rest = next_rest;
                let out_ptr = NonNull::from(part_slice).cast::<f32>();
                guard.tasks.push(PartitionTask {
                    row_offset: cur_offset,
                    out_ptr,
                    out_len: p_len,
                });
                cur_offset += p_len;
            }
            guard.generation = guard.generation.wrapping_add(1);
            guard.pending = bg_tasks;
            guard.next_task = 0;
            guard.op_ptr = SendOpPtr(core::ptr::from_ref(&op).cast::<()>());
            guard.thunk = Some(invoke::<F>);
            guard.first_error = None;
            guard.panicked = false;
            shared.work_cv.notify_all();
        }

        let _wait_guard = CompletionGuard { shared };
        let head_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| op(0, head_slice)));
        let mut guard = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
        while guard.pending > 0 {
            guard = shared
                .done_cv
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        if guard.panicked {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "DecodeWorkerPool".to_owned(),
                offset: 0,
                byte_len: 0,
                buffer_len: 0,
                reason: "worker thread panicked during row-parallel GEMV".to_owned(),
            });
        }
        match head_res {
            Ok(Ok(())) => {
                if let Some(err) = guard.first_error.take() {
                    return Err(err);
                }
                Ok(())
            }
            Ok(Err(err)) => Err(err),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }
}

impl Drop for DecodeWorkerPool {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            let mut guard = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
            guard.shutdown = true;
            shared.work_cv.notify_all();
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Pre-repacked `128-byte`-aligned `8x16` `i8` ternary / block-quantized projection matrix.
///
/// Unpacks `TQ1_0`, `TQ2_0`, `I2_S`, and `Q8_0` weight blocks once at load time into `[n_tile][blk][k_chunk][8][16]`
/// `i8` tiles alongside per-block `f32` scales so inference preserves bit-exact `i32` dot accumulation parity
/// without re-unpacking blocks per token.
#[derive(Debug, Clone)]
pub struct RepackedTernaryMatrix {
    quant: QuantType,
    rows: usize,
    cols: usize,
    n_tiles: usize,
    blocks_per_row: usize,
    block_elems: usize,
    block_k_chunks: usize,
    tiles: Vec<Aligned128>,
    block_scales: Vec<f32>,
    /// Compact packed 2-bit row-major payload retained for `TQ2_0` and `I2_S` `M = 1` decode
    /// to avoid `4x` DRAM traffic from reading expanded `i8` tiles.
    packed_rows: Vec<u8>,
    packed_row_bytes: usize,
    i2_s_scale: f32,
}

/// Reusable `8x16` `i8` activation tile scratch buffer allocated outside the transformer layer loop.
#[derive(Debug, Clone, Default)]
pub struct BitLinearActScratch {
    a_tiles: Vec<Aligned128>,
}

impl BitLinearActScratch {
    /// Creates an empty activation tile scratch buffer.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a_tiles: Vec::new(),
        }
    }

    /// Pre-allocates tile capacity for up to `max_cols` quantized `i8` activations.
    #[must_use]
    pub fn with_max_cols(max_cols: usize) -> Self {
        let k_chunks = max_cols.div_ceil(TILE_K);
        Self {
            a_tiles: vec![Aligned128::zeroed(); k_chunks],
        }
    }

    /// Grows internal scratch capacity if needed to cover at least `max_cols` columns.
    pub fn ensure_max_cols(&mut self, max_cols: usize) {
        let k_chunks = max_cols.div_ceil(TILE_K);
        if self.a_tiles.len() < k_chunks {
            self.a_tiles.resize(k_chunks, Aligned128::zeroed());
        }
    }

    fn prepare_block_tiles(&mut self, act_i8: &[i8], blocks_per_row: usize, block_k_chunks: usize) {
        let total_chunks = blocks_per_row * block_k_chunks;
        if self.a_tiles.len() < total_chunks {
            self.a_tiles.resize(total_chunks, Aligned128::zeroed());
        }
        let dst = Aligned128::slice_as_i8_mut(&mut self.a_tiles[..total_chunks]);
        prepare_a_tiles_slice(dst, act_i8, blocks_per_row, block_k_chunks);
    }
}

pub(crate) fn prepare_a_tiles_slice(
    dst: &mut [i8],
    act_i8: &[i8],
    blocks_per_row: usize,
    block_k_chunks: usize,
) {
    let total_chunks = blocks_per_row * block_k_chunks;
    for ch in 0..total_chunks {
        let src_start = ch * TILE_K;
        let ch_base = ch * TILE_BYTES;
        if src_start + TILE_K <= act_i8.len() {
            dst[ch_base..ch_base + TILE_K].copy_from_slice(&act_i8[src_start..src_start + TILE_K]);
        } else {
            let valid = act_i8.len().saturating_sub(src_start);
            if valid > 0 {
                dst[ch_base..ch_base + valid]
                    .copy_from_slice(&act_i8[src_start..src_start + valid]);
            }
            dst[ch_base + valid..ch_base + TILE_K].fill(0);
        }
        dst[ch_base + TILE_K..ch_base + TILE_BYTES].fill(0);
    }
}

impl RepackedTernaryMatrix {
    /// Repacks `view` into `128-byte`-aligned `8x16` `i8` tiles and per-block `f32` scales.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `view.quant()` is unsupported, dimensions mismatch,
    /// or backing bytes are truncated.
    pub fn from_tensor(view: &TensorView<'_>, rows: usize, cols: usize) -> Result<Self, K3Error> {
        let (mat, _) = Self::from_tensor_counted(view, rows, cols)?;
        Ok(mat)
    }

    /// Repacks `view` and returns the matrix together with the exact count of unpacked source blocks.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `view.quant()` is unsupported, dimensions mismatch,
    /// or backing bytes are truncated.
    #[expect(
        clippy::too_many_lines,
        reason = "validates block geometry and dispatches tile-parallel repacking across all ternary formats"
    )]
    pub fn from_tensor_counted(
        view: &TensorView<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(Self, u64), K3Error> {
        let quant = view.quant();
        let (block_elems, block_bytes, trailer_bytes) = BitNetRecipe::quant_block_layout(quant)
            .ok_or_else(|| K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: view.as_bytes().len(),
                reason: format!("unsupported quant for RepackedTernaryMatrix: {quant:?}"),
            })?;
        if rows == 0 || cols == 0 || cols % block_elems != 0 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: view.as_bytes().len(),
                reason: format!(
                    "RepackedTernaryMatrix dimensions [{rows}, {cols}] invalid for {quant:?} block size {block_elems}"
                ),
            });
        }
        let total_rows = BitNetRecipe::matrix_row_col_dims(view, cols, rows)?;
        let blocks_per_row = cols / block_elems;
        let payload_bytes = total_rows * blocks_per_row * block_bytes;
        let required_bytes = payload_bytes + trailer_bytes;
        let raw = view.as_bytes();
        if raw.len() < required_bytes {
            return Err(K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: raw.len(),
                reason: format!(
                    "weight buffer length {} is smaller than required {required_bytes} bytes",
                    raw.len()
                ),
            });
        }

        let i2_s_scale = if quant == QuantType::I2_S {
            extract_i2s_trailer(raw, payload_bytes, view)?
        } else {
            0.0_f32
        };

        let n_tiles = rows.div_ceil(TILE_N);
        let block_k_chunks = block_elems / TILE_K;
        let tile_blocks_per_row = blocks_per_row * block_k_chunks;
        let scale_elems_per_tile = blocks_per_row * TILE_N;
        let mut tiles = vec![Aligned128::zeroed(); n_tiles * tile_blocks_per_row];
        let mut block_scales = vec![0.0_f32; n_tiles * scale_elems_per_tile];
        let (packed_rows, packed_row_bytes) = if matches!(quant, QuantType::TQ2_0 | QuantType::I2_S)
        {
            let row_bytes = blocks_per_row * block_bytes;
            (raw[..rows * row_bytes].to_vec(), row_bytes)
        } else {
            (Vec::new(), 0)
        };
        let unpack_calls = AtomicU64::new(0);

        let repack_tile = |nt: usize,
                           tile_slice: &mut [Aligned128],
                           scale_slice: &mut [f32]|
         -> Result<u64, K3Error> {
            let tile_i8 = Aligned128::slice_as_i8_mut(tile_slice);
            let mut w_buf = [0_i8; 256];
            let mut local_calls = 0_u64;
            let r_base = nt * TILE_N;
            let tile_rows = (rows - r_base).min(TILE_N);
            for blk in 0..blocks_per_row {
                let scale_base = blk * TILE_N;
                let tile_blk_base = blk * block_k_chunks;
                for j in 0..tile_rows {
                    let row = r_base + j;
                    let boff = (row * blocks_per_row + blk) * block_bytes;
                    let scale = unpack_source_block(
                        quant,
                        &raw[boff..boff + block_bytes],
                        i2_s_scale,
                        &mut w_buf[..block_elems],
                    )?;
                    local_calls += 1;
                    scale_slice[scale_base + j] = scale;
                    for ch in 0..block_k_chunks {
                        let dst_off = (tile_blk_base + ch) * TILE_BYTES + j * TILE_K;
                        let src_off = ch * TILE_K;
                        tile_i8[dst_off..dst_off + TILE_K]
                            .copy_from_slice(&w_buf[src_off..src_off + TILE_K]);
                    }
                }
            }
            Ok(local_calls)
        };

        #[cfg(not(miri))]
        if n_tiles >= 4 {
            tiles
                .par_chunks_mut(tile_blocks_per_row)
                .zip(block_scales.par_chunks_mut(scale_elems_per_tile))
                .enumerate()
                .try_for_each(|(nt, (tile_slice, scale_slice))| {
                    let calls = repack_tile(nt, tile_slice, scale_slice)?;
                    unpack_calls.fetch_add(calls, Ordering::Relaxed);
                    Ok::<(), K3Error>(())
                })?;
            return Ok((
                Self {
                    quant,
                    rows,
                    cols,
                    n_tiles,
                    blocks_per_row,
                    block_elems,
                    block_k_chunks,
                    tiles,
                    block_scales,
                    packed_rows,
                    packed_row_bytes,
                    i2_s_scale,
                },
                unpack_calls.load(Ordering::Relaxed),
            ));
        }

        for (nt, (tile_slice, scale_slice)) in tiles
            .chunks_exact_mut(tile_blocks_per_row)
            .zip(block_scales.chunks_exact_mut(scale_elems_per_tile))
            .enumerate()
        {
            let calls = repack_tile(nt, tile_slice, scale_slice)?;
            unpack_calls.fetch_add(calls, Ordering::Relaxed);
        }

        Ok((
            Self {
                quant,
                rows,
                cols,
                n_tiles,
                blocks_per_row,
                block_elems,
                block_k_chunks,
                tiles,
                block_scales,
                packed_rows,
                packed_row_bytes,
                i2_s_scale,
            },
            unpack_calls.load(Ordering::Relaxed),
        ))
    }

    /// Quantization type of the source weight tensor.
    #[must_use]
    pub const fn quant(&self) -> QuantType {
        self.quant
    }

    /// Number of `TILE_N = 8` output-row tiles.
    #[must_use]
    pub const fn n_tiles(&self) -> usize {
        self.n_tiles
    }

    /// Output row count (`N`).
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Input column width (`K`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Source quantized blocks along each row (`cols / block_elems`).
    #[must_use]
    pub const fn blocks_per_row(&self) -> usize {
        self.blocks_per_row
    }

    /// Source elements per scale block (`256` for `TQ1_0`/`TQ2_0`, `128` for `I2_S`, `32` for `Q8_0`).
    #[must_use]
    pub const fn block_elems(&self) -> usize {
        self.block_elems
    }

    /// `16-element` `IME`/`RVV` chunks per scale block.
    #[must_use]
    pub const fn block_k_chunks(&self) -> usize {
        self.block_k_chunks
    }

    /// Total byte size of `128-byte`-aligned `8x16` `i8` tiles.
    #[must_use]
    pub fn aligned_bytes(&self) -> usize {
        self.tiles.len() * TILE_BYTES
    }

    /// Total bytes resident in cache (`aligned_bytes() + block_scales` bytes).
    #[must_use]
    pub fn total_resident_bytes(&self) -> usize {
        self.aligned_bytes() + self.block_scales.len() * size_of::<f32>()
    }

    /// Base pointer to the `128-byte`-aligned tile buffer.
    #[must_use]
    pub fn payload_ptr(&self) -> *const u8 {
        self.tiles.as_ptr().cast::<u8>()
    }

    /// Returns `true` when the tile buffer address is aligned to `128` bytes.
    #[must_use]
    pub fn is_128_byte_aligned(&self) -> bool {
        self.payload_ptr().addr() % WEIGHT_TILE_ALIGNMENT_BYTES == 0
    }

    /// Raw slice of `128-byte`-aligned tiles (`[n_tile][blk][k_chunk][8][16]`).
    #[must_use]
    pub fn tiles(&self) -> &[Aligned128] {
        &self.tiles
    }

    /// Per-block `f32` scales indexed as `[(nt * blocks_per_row + blk) * 8 + row_in_tile]`.
    #[must_use]
    pub fn block_scales(&self) -> &[f32] {
        &self.block_scales
    }

    pub(crate) fn tile_block_i8(&self, nt: usize, blk: usize) -> &[i8] {
        let b_i8 = Aligned128::slice_as_i8(&self.tiles);
        let blk_stride = self.block_k_chunks * TILE_BYTES;
        let idx = (nt * self.blocks_per_row + blk) * blk_stride;
        &b_i8[idx..idx + blk_stride]
    }

    pub(crate) fn tile_block_scales(&self, nt: usize, blk: usize) -> &[f32] {
        let base = (nt * self.blocks_per_row + blk) * TILE_N;
        &self.block_scales[base..base + TILE_N]
    }

    /// Reconstructs logical weight row `row` into `out` (`out.len() == self.cols()`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `row >= self.rows()` or `out.len() != self.cols()`.
    pub fn dequantize_row(&self, row: usize, out: &mut [f32]) -> Result<(), K3Error> {
        if row >= self.rows || out.len() != self.cols {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "RepackedTernaryMatrix::dequantize_row".to_owned(),
                offset: row,
                byte_len: size_of_val(out),
                buffer_len: self.cols * size_of::<f32>(),
                reason: format!(
                    "invalid row ({row}/{}) or output width ({}/{})",
                    self.rows,
                    out.len(),
                    self.cols
                ),
            });
        }
        let nt = row / TILE_N;
        let j = row % TILE_N;
        let tile_i8 = Aligned128::slice_as_i8(&self.tiles);
        for blk in 0..self.blocks_per_row {
            let scale = self.block_scales[(nt * self.blocks_per_row + blk) * TILE_N + j];
            let tile_blk_base = (nt * self.blocks_per_row + blk) * self.block_k_chunks;
            for ch in 0..self.block_k_chunks {
                let src_off = (tile_blk_base + ch) * TILE_BYTES + j * TILE_K;
                let dst_off = blk * self.block_elems + ch * TILE_K;
                for k in 0..TILE_K {
                    out[dst_off + k] = f32::from(tile_i8[src_off + k]) * scale;
                }
            }
        }
        Ok(())
    }

    /// Returns exact `(dot_i32, block_scale)` pairs for every block in `row` using repacked `8x16`
    /// tiles without calling block unpackers.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `row >= self.rows()` or `act_i8.len() != self.cols()`.
    pub fn dot_blocks_i32(&self, row: usize, act_i8: &[i8]) -> Result<Vec<(i32, f32)>, K3Error> {
        if row >= self.rows || act_i8.len() != self.cols {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "RepackedTernaryMatrix::dot_blocks_i32".to_owned(),
                offset: row,
                byte_len: act_i8.len(),
                buffer_len: self.cols,
                reason: format!(
                    "invalid row ({row}/{}) or activation length ({}/{})",
                    self.rows,
                    act_i8.len(),
                    self.cols
                ),
            });
        }
        let mut scratch = BitLinearActScratch::with_max_cols(self.cols);
        scratch.prepare_block_tiles(act_i8, self.blocks_per_row, self.block_k_chunks);

        let nt = row / TILE_N;
        let j = row % TILE_N;
        let a_i8 = Aligned128::slice_as_i8(&scratch.a_tiles);
        let b_i8 = Aligned128::slice_as_i8(&self.tiles);
        let blk_stride = self.block_k_chunks * TILE_BYTES;
        let mut dots = Vec::with_capacity(self.blocks_per_row);

        for blk in 0..self.blocks_per_row {
            let a_blk = &a_i8[blk * blk_stride..(blk + 1) * blk_stride];
            let b_idx = (nt * self.blocks_per_row + blk) * blk_stride;
            let b_blk = &b_i8[b_idx..b_idx + blk_stride];
            let dot_c = compute_tile_row0_dots(a_blk, b_blk, self.block_k_chunks);
            let scale = self.block_scales[(nt * self.blocks_per_row + blk) * TILE_N + j];
            dots.push((dot_c[j], scale));
        }
        Ok(dots)
    }

    /// Executes `BitLinear` matrix-vector product `out = W_repacked * (act_i8 * act_scale)` from
    /// pre-repacked `128-byte` `8x16` `i8` tiles.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `out.len() > self.rows()` or `act_i8.len() != self.cols()`.
    pub fn bitlinear_gemv(
        &self,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
    ) -> Result<(), K3Error> {
        let mut scratch = BitLinearActScratch::with_max_cols(self.cols);
        self.bitlinear_gemv_with_scratch(out, act_i8, act_scale, &mut scratch)
    }

    /// Number of `i8` elements required in an activation tile buffer for GEMV (`blocks * chunks * 128`).
    #[must_use]
    pub const fn a_tiles_i8_len(&self) -> usize {
        self.blocks_per_row * self.block_k_chunks * TILE_BYTES
    }

    /// Executes `BitLinear` GEMV using a caller-owned reusable [`BitLinearActScratch`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `out.len() > self.rows()` or `act_i8.len() != self.cols()`.
    pub fn bitlinear_gemv_with_scratch(
        &self,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        scratch: &mut BitLinearActScratch,
    ) -> Result<(), K3Error> {
        if out.len() > self.rows || act_i8.len() != self.cols {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "RepackedTernaryMatrix::bitlinear_gemv".to_owned(),
                offset: 0,
                byte_len: out.len(),
                buffer_len: self.rows,
                reason: format!(
                    "GEMV shape mismatch: out {} <= {}, act {} == {}",
                    out.len(),
                    self.rows,
                    act_i8.len(),
                    self.cols
                ),
            });
        }
        if out.is_empty() {
            return Ok(());
        }

        if self.has_packed_ternary() {
            self.eval_packed_ternary_rows(out, 0, act_i8, act_scale);
            return Ok(());
        }

        scratch.prepare_block_tiles(act_i8, self.blocks_per_row, self.block_k_chunks);
        let a_i8 = Aligned128::slice_as_i8(&scratch.a_tiles);
        let used = self.a_tiles_i8_len();
        self.eval_tile_range(out, 0, &a_i8[..used], act_scale);
        Ok(())
    }

    /// Executes zero-allocation row-parallel `BitLinear` GEMV using caller-owned activation tile
    /// scratch (`a_tiles_i8.len() >= self.a_tiles_i8_len()`) and [`DecodeWorkerPool`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on shape or scratch capacity mismatch.
    pub fn bitlinear_gemv_with_a_tiles_pool(
        &self,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        a_tiles_i8: &mut [i8],
        pool: &DecodeWorkerPool,
    ) -> Result<(), K3Error> {
        self.bitlinear_gemv_with_prepared_a_tiles_pool(
            out, act_i8, act_scale, a_tiles_i8, pool, true,
        )
    }

    pub(crate) fn bitlinear_gemv_with_prepared_a_tiles_pool(
        &self,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        a_tiles_i8: &mut [i8],
        pool: &DecodeWorkerPool,
        prepare_a_tiles: bool,
    ) -> Result<(), K3Error> {
        let needed_a = self.a_tiles_i8_len();
        if out.len() > self.rows || act_i8.len() != self.cols || a_tiles_i8.len() < needed_a {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "RepackedTernaryMatrix::bitlinear_gemv".to_owned(),
                offset: 0,
                byte_len: out.len(),
                buffer_len: self.rows,
                reason: format!(
                    "GEMV shape/scratch mismatch: out {} <= {}, act {} == {}, a_tiles {} >= {needed_a}",
                    out.len(),
                    self.rows,
                    act_i8.len(),
                    self.cols,
                    a_tiles_i8.len()
                ),
            });
        }
        if out.is_empty() {
            return Ok(());
        }

        if self.has_packed_ternary() {
            return pool.par_for_each_rows(out, TILE_N, |row_offset, chunk| {
                self.eval_packed_ternary_rows(chunk, row_offset, act_i8, act_scale);
                Ok(())
            });
        }

        let a_active = &mut a_tiles_i8[..needed_a];
        if prepare_a_tiles {
            prepare_a_tiles_slice(a_active, act_i8, self.blocks_per_row, self.block_k_chunks);
        }
        let a_ro: &[i8] = a_active;
        pool.par_for_each_rows(out, TILE_N, |row_offset, chunk| {
            self.eval_tile_range(chunk, row_offset, a_ro, act_scale);
            Ok(())
        })
    }

    #[inline]
    fn has_packed_ternary(&self) -> bool {
        matches!(self.quant, QuantType::TQ2_0 | QuantType::I2_S) && !self.packed_rows.is_empty()
    }

    fn eval_packed_ternary_rows(
        &self,
        out_chunk: &mut [f32],
        row_offset: usize,
        act_i8: &[i8],
        act_scale: f32,
    ) {
        match self.quant {
            QuantType::TQ2_0 => eval_tq2_0_packed_rows(
                out_chunk,
                &self.packed_rows,
                self.packed_row_bytes,
                row_offset,
                self.blocks_per_row,
                act_i8,
                act_scale,
            ),
            QuantType::I2_S => eval_i2_s_packed_rows(
                out_chunk,
                &self.packed_rows,
                self.packed_row_bytes,
                row_offset,
                self.blocks_per_row,
                act_i8,
                self.i2_s_scale * act_scale,
            ),
            _ => unreachable!("has_packed_ternary guards TQ2_0 and I2_S"),
        }
    }

    fn eval_tile_range(
        &self,
        out_chunk: &mut [f32],
        row_offset: usize,
        a_i8: &[i8],
        act_scale: f32,
    ) {
        debug_assert_eq!(row_offset % TILE_N, 0);
        let first_nt = row_offset / TILE_N;
        let b_i8 = Aligned128::slice_as_i8(&self.tiles);
        let blk_stride = self.block_k_chunks * TILE_BYTES;
        let local_n_tiles = out_chunk.len().div_ceil(TILE_N);
        let is_ternary = matches!(
            self.quant,
            QuantType::TQ1_0 | QuantType::TQ2_0 | QuantType::I2_S
        );

        for local_nt in 0..local_n_tiles {
            let nt = first_nt + local_nt;
            let local_base = local_nt * TILE_N;
            let tile_rows = (out_chunk.len() - local_base).min(TILE_N);
            let mut row_sums = [0.0_f32; TILE_N];

            for blk in 0..self.blocks_per_row {
                let a_blk = &a_i8[blk * blk_stride..(blk + 1) * blk_stride];
                let b_idx = (nt * self.blocks_per_row + blk) * blk_stride;
                let b_blk = &b_i8[b_idx..b_idx + blk_stride];
                let dot_c =
                    compute_tile_row0_dots_for_quant(a_blk, b_blk, self.block_k_chunks, is_ternary);
                let scale_base = (nt * self.blocks_per_row + blk) * TILE_N;

                for j in 0..tile_rows {
                    let effective_scale = self.block_scales[scale_base + j] * act_scale;
                    #[expect(
                        clippy::cast_precision_loss,
                        reason = "block int32 accumulation fits safely in f32 mantissa"
                    )]
                    {
                        row_sums[j] += (dot_c[j] as f32) * effective_scale;
                    }
                }
            }
            out_chunk[local_base..local_base + tile_rows].copy_from_slice(&row_sums[..tile_rows]);
        }
    }

    /// Executes batched multi-token `BitLinear` matrix-matrix product `[M, K] x [N, K]^T -> [M, N]`
    /// over pre-repacked `128-byte` `8x16` `i8` tiles and a shared
    /// [`BatchedSubLnActivations`](crate::BatchedSubLnActivations) batch.
    ///
    /// Lazily packs `act` into `128-byte`-aligned `8x16` activation tiles once for this block layout,
    /// amortizing subsequent sibling projections (`Q/K/V` and `Gate/Up`) without repacking.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `act.m() == 0`, `act.cols() != self.cols()`, or
    /// `out.len()` is not `M * out_rows` with `out_rows <= self.rows()`.
    pub fn bitlinear_gemm(
        &self,
        out: &mut [f32],
        act: &mut crate::prefill::BatchedSubLnActivations,
    ) -> Result<(), K3Error> {
        let _ = crate::prefill::bitlinear_gemm_repacked(out, self, act)?;
        Ok(())
    }

    /// Executes per-32-element `Q8_0 x Q8_0` matrix-vector multiplication for non-kernel `Q8_0` LM heads.
    #[cfg(not(feature = "with-kernels"))]
    fn gemv_q8_per32_blocks_with_scratch_pool(
        &self,
        out: &mut [f32],
        hidden: &[f32],
        x_q: &mut [i8],
        x_scales: &mut [f32],
        a_tiles_i8: &mut [i8],
        pool: &DecodeWorkerPool,
    ) -> Result<(), K3Error> {
        let needed_a = self.a_tiles_i8_len();
        if out.len() > self.rows
            || hidden.len() != self.cols
            || self.quant != QuantType::Q8_0
            || x_q.len() < self.cols
            || x_scales.len() < self.blocks_per_row
            || a_tiles_i8.len() < needed_a
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "RepackedTernaryMatrix::gemv_q8_per32_blocks".to_owned(),
                offset: 0,
                byte_len: out.len(),
                buffer_len: self.rows,
                reason: "Q8_0 LM head projection dimension mismatch".to_owned(),
            });
        }
        if out.is_empty() {
            return Ok(());
        }

        let x_q_active = &mut x_q[..self.cols];
        let x_scales_active = &mut x_scales[..self.blocks_per_row];
        for blk in 0..self.blocks_per_row {
            let sub = &hidden[blk * 32..(blk + 1) * 32];
            x_scales_active[blk] =
                quantize_q8_block32(sub, &mut x_q_active[blk * 32..(blk + 1) * 32]);
        }
        let a_active = &mut a_tiles_i8[..needed_a];
        prepare_a_tiles_slice(
            a_active,
            x_q_active,
            self.blocks_per_row,
            self.block_k_chunks,
        );

        let a_i8: &[i8] = a_active;
        let x_scales_ro: &[f32] = x_scales_active;
        let b_i8 = Aligned128::slice_as_i8(&self.tiles);
        let blk_stride = self.block_k_chunks * TILE_BYTES;

        pool.par_for_each_rows(out, TILE_N, |row_offset, out_chunk| {
            let first_nt = row_offset / TILE_N;
            let local_n_tiles = out_chunk.len().div_ceil(TILE_N);
            for local_nt in 0..local_n_tiles {
                let nt = first_nt + local_nt;
                let local_base = local_nt * TILE_N;
                let tile_rows = (out_chunk.len() - local_base).min(TILE_N);
                let mut row_sums = [0.0_f32; TILE_N];
                for blk in 0..self.blocks_per_row {
                    let a_blk = &a_i8[blk * blk_stride..(blk + 1) * blk_stride];
                    let b_idx = (nt * self.blocks_per_row + blk) * blk_stride;
                    let b_blk = &b_i8[b_idx..b_idx + blk_stride];
                    let dot_c = compute_tile_row0_dots(a_blk, b_blk, self.block_k_chunks);
                    let scale_base = (nt * self.blocks_per_row + blk) * TILE_N;
                    for j in 0..tile_rows {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "32-element int32 block sum fits in f32 mantissa"
                        )]
                        {
                            row_sums[j] += (dot_c[j] as f32)
                                * self.block_scales[scale_base + j]
                                * x_scales_ro[blk];
                        }
                    }
                }
                out_chunk[local_base..local_base + tile_rows]
                    .copy_from_slice(&row_sums[..tile_rows]);
            }
            Ok(())
        })
    }
}

#[cfg(not(feature = "with-kernels"))]
fn quantize_q8_block32(src: &[f32], dst: &mut [i8]) -> f32 {
    let mut amax = 0.0_f32;
    for &v in src {
        if v.is_finite() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
    }
    if amax <= 0.0 || !amax.is_finite() {
        dst.fill(0);
        return 0.0;
    }
    let scale = amax / 127.0;
    let inv = 1.0 / scale;
    for (out, &v) in dst.iter_mut().zip(src) {
        let q = if v.is_finite() {
            (v * inv).round().clamp(-127.0, 127.0)
        } else {
            0.0
        };
        #[expect(clippy::cast_possible_truncation, reason = "clamped to [-127, 127]")]
        {
            *out = q as i8;
        }
    }
    scale
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_lines,
    reason = "single-pass 1x8 RVV 1.0 asm kernel reusing v8 across 8 weight rows with explicit vector clobbers"
)]
#[inline]
fn compute_tile_row0_dots_rvv(a_blk: &[i8], b_blk: &[i8], k_chunks: usize) -> [i32; TILE_N] {
    let mut out = [0_i32; TILE_N];
    if k_chunks == 0 {
        return out;
    }
    assert!(a_blk.len() >= k_chunks * TILE_BYTES);
    assert!(b_blk.len() >= k_chunks * TILE_BYTES);
    let pa = a_blk.as_ptr();
    let pb = b_blk.as_ptr();
    let rem_chunks = k_chunks;
    let out_ptr = out.as_mut_ptr();
    // SAFETY: Caller asserted `a_blk` and `b_blk` hold at least `k_chunks * 128` readable `i8`
    // bytes and `out` has `TILE_N = 8` writable `i32` slots. Uses baseline RVV 1.0 (`+v`, valid on
    // any `VLEN >= 128`): `vsetivli zero, 16, e8, m1` loads 16-byte rows into non-overlapping `m1`
    // registers, `vwmul.vv` widens into even `e16, m2` pairs `v10..v17`, and `vwredsum.vs`
    // reduces exact `i32` sums into scalar element 0 of `v24..v31` (`e32, m1`).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v24, 0",
            "vmv.v.i v25, 0",
            "vmv.v.i v26, 0",
            "vmv.v.i v27, 0",
            "vmv.v.i v28, 0",
            "vmv.v.i v29, 0",
            "vmv.v.i v30, 0",
            "vmv.v.i v31, 0",
            "2:",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v8, ({pa})",
            "addi t0, {pb}, 16",
            "addi t1, {pb}, 32",
            "addi t2, {pb}, 48",
            "vle8.v v1, ({pb})",
            "vle8.v v2, (t0)",
            "vle8.v v3, (t1)",
            "vle8.v v4, (t2)",
            "vwmul.vv v10, v8, v1",
            "vwmul.vv v12, v8, v2",
            "vwmul.vv v14, v8, v3",
            "vwmul.vv v16, v8, v4",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v24, v10, v24",
            "vwredsum.vs v25, v12, v25",
            "vwredsum.vs v26, v14, v26",
            "vwredsum.vs v27, v16, v27",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "addi t0, {pb}, 64",
            "addi t1, {pb}, 80",
            "addi t2, {pb}, 96",
            "addi t3, {pb}, 112",
            "vle8.v v1, (t0)",
            "vle8.v v2, (t1)",
            "vle8.v v3, (t2)",
            "vle8.v v4, (t3)",
            "vwmul.vv v10, v8, v1",
            "vwmul.vv v12, v8, v2",
            "vwmul.vv v14, v8, v3",
            "vwmul.vv v16, v8, v4",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v28, v10, v28",
            "vwredsum.vs v29, v12, v29",
            "vwredsum.vs v30, v14, v30",
            "vwredsum.vs v31, v16, v31",
            "addi {pa}, {pa}, 128",
            "addi {pb}, {pb}, 128",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v24",
            "sw t0, 0({pout})",
            "vmv.x.s t0, v25",
            "sw t0, 4({pout})",
            "vmv.x.s t0, v26",
            "sw t0, 8({pout})",
            "vmv.x.s t0, v27",
            "sw t0, 12({pout})",
            "vmv.x.s t0, v28",
            "sw t0, 16({pout})",
            "vmv.x.s t0, v29",
            "sw t0, 20({pout})",
            "vmv.x.s t0, v30",
            "sw t0, 24({pout})",
            "vmv.x.s t0, v31",
            "sw t0, 28({pout})",
            pa = inout(reg) pa => _,
            pb = inout(reg) pb => _,
            rem = inout(reg) rem_chunks => _,
            pout = in(reg) out_ptr,
            out("t0") _,
            out("t1") _,
            out("t2") _,
            out("t3") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v8") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
    }
    out
}

#[cfg(any(not(target_arch = "riscv64"), miri, test))]
#[inline]
pub(crate) fn compute_tile_row0_dots_scalar(
    a_blk: &[i8],
    b_blk: &[i8],
    k_chunks: usize,
) -> [i32; TILE_N] {
    let mut out = [0_i32; TILE_N];
    for ch in 0..k_chunks {
        let a_row = &a_blk[ch * TILE_BYTES..ch * TILE_BYTES + TILE_K];
        let b_base = ch * TILE_BYTES;
        for j in 0..TILE_N {
            let b_row = &b_blk[b_base + j * TILE_K..b_base + (j + 1) * TILE_K];
            let mut acc = 0_i32;
            for k in 0..TILE_K {
                acc += i32::from(a_row[k]) * i32::from(b_row[k]);
            }
            out[j] += acc;
        }
    }
    out
}

/// Accumulates `w * a` vertically across all `k_chunks` inside `e16,m2` registers (`v16..v31`)
/// for ternary weights (`w in {-1, 0, 1}`, max partial sum `<= k_chunks * 128`), deferring
/// horizontal `vwredsum.vs` to once per block instead of once per `16`-element chunk.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_lines,
    reason = "single-pass 1x8 ternary RVV 1.0 kernel with deferred block-end vwredsum.vs"
)]
#[inline]
fn compute_tile_row0_dots_ternary_rvv(
    a_blk: &[i8],
    b_blk: &[i8],
    k_chunks: usize,
) -> [i32; TILE_N] {
    let mut out = [0_i32; TILE_N];
    if k_chunks == 0 {
        return out;
    }
    assert!(a_blk.len() >= k_chunks * TILE_BYTES);
    assert!(b_blk.len() >= k_chunks * TILE_BYTES);
    let pa = a_blk.as_ptr();
    let pb = b_blk.as_ptr();
    let rem_chunks = k_chunks;
    let out_ptr = out.as_mut_ptr();
    // SAFETY: Caller verified `a_blk` and `b_blk` hold `>= k_chunks * 128` bytes, `k_chunks <= 64`,
    // and weights are ternary `{-1, 0, 1}` so per-lane `i16` sums never exceed `64 * 128 = 8192`.
    // Accumulators `v16..v31` (`8 x e16,m2`) are completely disjoint from `v1..v9` (`e8,m1`) and
    // final reduction registers `v0..v7` (`e32,m1`).
    unsafe {
        core::arch::asm!(
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vmv.v.i v16, 0",
            "vmv.v.i v18, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v22, 0",
            "vmv.v.i v24, 0",
            "vmv.v.i v26, 0",
            "vmv.v.i v28, 0",
            "vmv.v.i v30, 0",
            "2:",
            "vsetivli zero, 16, e8, m1, ta, ma",
            "vle8.v v8, ({pa})",
            "addi t0, {pb}, 16",
            "addi t1, {pb}, 32",
            "addi t2, {pb}, 48",
            "addi t3, {pb}, 64",
            "vle8.v v1, ({pb})",
            "vle8.v v2, (t0)",
            "vle8.v v3, (t1)",
            "vle8.v v4, (t2)",
            "vle8.v v5, (t3)",
            "addi t0, {pb}, 80",
            "addi t1, {pb}, 96",
            "addi t2, {pb}, 112",
            "vle8.v v6, (t0)",
            "vle8.v v7, (t1)",
            "vle8.v v9, (t2)",
            "vwmacc.vv v16, v8, v1",
            "vwmacc.vv v18, v8, v2",
            "vwmacc.vv v20, v8, v3",
            "vwmacc.vv v22, v8, v4",
            "vwmacc.vv v24, v8, v5",
            "vwmacc.vv v26, v8, v6",
            "vwmacc.vv v28, v8, v7",
            "vwmacc.vv v30, v8, v9",
            "addi {pa}, {pa}, 128",
            "addi {pb}, {pb}, 128",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vmv.v.i v1, 0",
            "vmv.v.i v2, 0",
            "vmv.v.i v3, 0",
            "vmv.v.i v4, 0",
            "vmv.v.i v5, 0",
            "vmv.v.i v6, 0",
            "vmv.v.i v7, 0",
            "vsetivli zero, 16, e16, m2, ta, ma",
            "vwredsum.vs v0, v16, v0",
            "vwredsum.vs v1, v18, v1",
            "vwredsum.vs v2, v20, v2",
            "vwredsum.vs v3, v22, v3",
            "vwredsum.vs v4, v24, v4",
            "vwredsum.vs v5, v26, v5",
            "vwredsum.vs v6, v28, v6",
            "vwredsum.vs v7, v30, v7",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t0, v0",
            "sw t0, 0({pout})",
            "vmv.x.s t0, v1",
            "sw t0, 4({pout})",
            "vmv.x.s t0, v2",
            "sw t0, 8({pout})",
            "vmv.x.s t0, v3",
            "sw t0, 12({pout})",
            "vmv.x.s t0, v4",
            "sw t0, 16({pout})",
            "vmv.x.s t0, v5",
            "sw t0, 20({pout})",
            "vmv.x.s t0, v6",
            "sw t0, 24({pout})",
            "vmv.x.s t0, v7",
            "sw t0, 28({pout})",
            pa = inout(reg) pa => _,
            pb = inout(reg) pb => _,
            rem = inout(reg) rem_chunks => _,
            pout = in(reg) out_ptr,
            out("t0") _,
            out("t1") _,
            out("t2") _,
            out("t3") _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
    }
    out
}

#[inline]
fn compute_tile_row0_dots_for_quant(
    a_blk: &[i8],
    b_blk: &[i8],
    k_chunks: usize,
    is_ternary: bool,
) -> [i32; TILE_N] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        if is_ternary && k_chunks <= 64 {
            compute_tile_row0_dots_ternary_rvv(a_blk, b_blk, k_chunks)
        } else {
            compute_tile_row0_dots_rvv(a_blk, b_blk, k_chunks)
        }
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        let _ = is_ternary;
        compute_tile_row0_dots_scalar(a_blk, b_blk, k_chunks)
    }
}

#[inline]
fn compute_tile_row0_dots(a_blk: &[i8], b_blk: &[i8], k_chunks: usize) -> [i32; TILE_N] {
    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        compute_tile_row0_dots_rvv(a_blk, b_blk, k_chunks)
    }
    #[cfg(any(not(target_arch = "riscv64"), miri))]
    {
        compute_tile_row0_dots_scalar(a_blk, b_blk, k_chunks)
    }
}

#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
fn has_vlen_at_least_256() -> bool {
    static VLEN_GE_256: OnceLock<bool> = OnceLock::new();
    *VLEN_GE_256.get_or_init(|| {
        let vlenb: usize;
        // SAFETY: `vlenb` is a read-only RVV CSR present whenever `+v` is enabled.
        unsafe {
            core::arch::asm!(
                "csrr {}, vlenb",
                out(reg) vlenb,
                options(nomem, nostack, preserves_flags),
            );
        }
        vlenb >= 32
    })
}

#[inline]
fn dot_tq2_0_block_packed_scalar(block: &[u8], act: &[i8]) -> i32 {
    debug_assert!(block.len() >= 66 && act.len() >= 256);
    let mut acc = 0_i32;
    for j_half in 0..2 {
        let j = j_half * 32;
        let qs_half = &block[j..j + 32];
        for l in 0..4 {
            let shift = l * 2;
            let x_slice = &act[j * 4 + l * 32..j * 4 + (l + 1) * 32];
            for m in 0..32 {
                #[expect(
                    clippy::cast_possible_wrap,
                    reason = "2-bit ternary code 0..=3 minus 1 fits in i8"
                )]
                let w = (((qs_half[m] >> shift) & 0x03) as i8) - 1;
                acc += i32::from(w) * i32::from(x_slice[m]);
            }
        }
    }
    acc
}

#[inline]
fn dot_i2_s_row_packed_scalar(row_bytes: &[u8], act: &[i8], blocks_per_row: usize) -> i32 {
    let mut acc = 0_i32;
    for blk in 0..blocks_per_row {
        let b = &row_bytes[blk * 32..(blk + 1) * 32];
        let x = &act[blk * 128..(blk + 1) * 128];
        for gp in 0..32 {
            let p = b[gp];
            #[expect(
                clippy::cast_possible_wrap,
                reason = "2-bit ternary code 0..=3 minus 1 fits in i8"
            )]
            {
                let w0 = (((p >> 6) & 0x03) as i8) - 1;
                let w1 = (((p >> 4) & 0x03) as i8) - 1;
                let w2 = (((p >> 2) & 0x03) as i8) - 1;
                let w3 = ((p & 0x03) as i8) - 1;
                acc += i32::from(w0) * i32::from(x[gp]);
                acc += i32::from(w1) * i32::from(x[32 + gp]);
                acc += i32::from(w2) * i32::from(x[64 + gp]);
                acc += i32::from(w3) * i32::from(x[96 + gp]);
            }
        }
    }
    acc
}

/// Fused 4-row packed `TQ2_0` RVV 1.0 kernel (`VLEN >= 256`, `vl = 32`).
/// Loops across all `blocks_per_row` blocks inside a single call with unrolled halves,
/// unsigned-code `vwmaccsu.vv` plus a single per-block activation-sum subtraction (eliminating
/// all `vadd.vi -1` ops), inline scalar normal-range `F16` block-scale conversion (falling back
/// to `lut` only for zero/subnormal/inf/NaN), and Zicbop `prefetch.r` hints.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "fused 4-row packed TQ2_0 RVV 1.0 row loop with explicit register clobbers"
)]
#[inline]
fn dot_tq2_0_4row_rvv(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[i8],
    blocks_per_row: usize,
    lut: &[f32; 65536],
    act_scale: f32,
) -> [f32; 4] {
    if blocks_per_row == 0 {
        return [0.0_f32; 4];
    }
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    let px = act.as_ptr();
    let lut_ptr = lut.as_ptr();
    let rem = blocks_per_row;
    let vl: usize = 32;
    let c0400: usize = 0x0400;
    let c7bff: usize = 0x7BFF;
    let c3800: usize = 0x3800_0000;
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    // SAFETY: Caller verified `has_vlen_at_least_256()` so `VLMAX(e8, m1) >= 32` and
    // `VLMAX(e16, m2) >= 32`. Each row holds `blocks_per_row * 66` readable bytes, `act` holds
    // `blocks_per_row * 256` `i8` elements, and `lut` holds `65536` `f32` elements (indexed by
    // zero-extended `lhu` `0..=65535`). Accumulators `v8..v15` (`4 x e16,m2`) hold
    // `sum(c * x)` with `|acc| <= 8 * 3 * 128 = 3072 < 32767`; `v2:v3` holds `sum(x)` with
    // `|xsum| <= 8 * 128 = 1024 < 32767`. Since `sum((c - 1) * x) = sum(c * x) - sum(x)`,
    // subtracting the reduced `xsum` once per block yields exact ternary dot products.
    // All register groups are disjoint and `v0` is untouched. `ori zero, rs, 257` is the
    // RV64 Zicbop `prefetch.r 256(rs)` HINT encoding (safe no-op if Zicbop is absent).
    unsafe {
        core::arch::asm!(
            "3:",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vmv.v.i v2, 0",
            "vmv.v.i v8, 0",
            "vmv.v.i v10, 0",
            "vmv.v.i v12, 0",
            "vmv.v.i v14, 0",
            "vsetvli zero, {vl}, e8, m1, ta, ma",
            // --- j_half = 0 (bytes 0..32, elems 0..128) ---
            "vle8.v v16, ({p0})",
            "vle8.v v17, ({p1})",
            "vle8.v v18, ({p2})",
            "vle8.v v19, ({p3})",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vand.vi v20, v16, 3",
            "vand.vi v21, v17, 3",
            "vand.vi v22, v18, 3",
            "vand.vi v23, v19, 3",
            "vwmaccsu.vv v8, v24, v20",
            "vwmaccsu.vv v10, v24, v21",
            "vwmaccsu.vv v12, v24, v22",
            "vwmaccsu.vv v14, v24, v23",
            "vsrl.vi v16, v16, 2",
            "vsrl.vi v17, v17, 2",
            "vsrl.vi v18, v18, 2",
            "vsrl.vi v19, v19, 2",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vand.vi v20, v16, 3",
            "vand.vi v21, v17, 3",
            "vand.vi v22, v18, 3",
            "vand.vi v23, v19, 3",
            "vwmaccsu.vv v8, v24, v20",
            "vwmaccsu.vv v10, v24, v21",
            "vwmaccsu.vv v12, v24, v22",
            "vwmaccsu.vv v14, v24, v23",
            "vsrl.vi v16, v16, 2",
            "vsrl.vi v17, v17, 2",
            "vsrl.vi v18, v18, 2",
            "vsrl.vi v19, v19, 2",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vand.vi v20, v16, 3",
            "vand.vi v21, v17, 3",
            "vand.vi v22, v18, 3",
            "vand.vi v23, v19, 3",
            "vwmaccsu.vv v8, v24, v20",
            "vwmaccsu.vv v10, v24, v21",
            "vwmaccsu.vv v12, v24, v22",
            "vwmaccsu.vv v14, v24, v23",
            "vsrl.vi v16, v16, 2",
            "vsrl.vi v17, v17, 2",
            "vsrl.vi v18, v18, 2",
            "vsrl.vi v19, v19, 2",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vwmaccsu.vv v8, v24, v16",
            "vwmaccsu.vv v10, v24, v17",
            "vwmaccsu.vv v12, v24, v18",
            "vwmaccsu.vv v14, v24, v19",
            "addi {p0}, {p0}, 32",
            "addi {p1}, {p1}, 32",
            "addi {p2}, {p2}, 32",
            "addi {p3}, {p3}, 32",
            // --- j_half = 1 (bytes 32..64, elems 128..256) ---
            "vle8.v v16, ({p0})",
            "vle8.v v17, ({p1})",
            "vle8.v v18, ({p2})",
            "vle8.v v19, ({p3})",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vand.vi v20, v16, 3",
            "vand.vi v21, v17, 3",
            "vand.vi v22, v18, 3",
            "vand.vi v23, v19, 3",
            "vwmaccsu.vv v8, v24, v20",
            "vwmaccsu.vv v10, v24, v21",
            "vwmaccsu.vv v12, v24, v22",
            "vwmaccsu.vv v14, v24, v23",
            "vsrl.vi v16, v16, 2",
            "vsrl.vi v17, v17, 2",
            "vsrl.vi v18, v18, 2",
            "vsrl.vi v19, v19, 2",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vand.vi v20, v16, 3",
            "vand.vi v21, v17, 3",
            "vand.vi v22, v18, 3",
            "vand.vi v23, v19, 3",
            "vwmaccsu.vv v8, v24, v20",
            "vwmaccsu.vv v10, v24, v21",
            "vwmaccsu.vv v12, v24, v22",
            "vwmaccsu.vv v14, v24, v23",
            "vsrl.vi v16, v16, 2",
            "vsrl.vi v17, v17, 2",
            "vsrl.vi v18, v18, 2",
            "vsrl.vi v19, v19, 2",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vand.vi v20, v16, 3",
            "vand.vi v21, v17, 3",
            "vand.vi v22, v18, 3",
            "vand.vi v23, v19, 3",
            "vwmaccsu.vv v8, v24, v20",
            "vwmaccsu.vv v10, v24, v21",
            "vwmaccsu.vv v12, v24, v22",
            "vwmaccsu.vv v14, v24, v23",
            "vsrl.vi v16, v16, 2",
            "vsrl.vi v17, v17, 2",
            "vsrl.vi v18, v18, 2",
            "vsrl.vi v19, v19, 2",
            "vle8.v v24, ({px})",
            "addi {px}, {px}, 32",
            "vwadd.wv v2, v2, v24",
            "vwmaccsu.vv v8, v24, v16",
            "vwmaccsu.vv v10, v24, v17",
            "vwmaccsu.vv v12, v24, v18",
            "vwmaccsu.vv v14, v24, v19",
            // Reduce once per 256-elem block, subtract xsum, and convert normal F16 scales inline.
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v4, 0",
            "vmv.v.i v5, 0",
            "vmv.v.i v6, 0",
            "vmv.v.i v7, 0",
            "vmv.v.i v26, 0",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vwredsum.vs v4, v8, v4",
            "vwredsum.vs v5, v10, v5",
            "vwredsum.vs v6, v12, v6",
            "vwredsum.vs v7, v14, v7",
            "vwredsum.vs v26, v2, v26",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.x.s t2, v26",
            // Row 0
            "vmv.x.s t0, v4",
            "lhu t1, 32({p0})",
            "addi {p0}, {p0}, 34",
            "sub t0, t0, t2",
            "fcvt.s.w {ft1}, t0",
            "slli t3, t1, 49",
            "srli t3, t3, 49",
            "bltu t3, {c0400}, 10f",
            "bgtu t3, {c7bff}, 10f",
            "slli t3, t3, 13",
            "add t3, t3, {c3800}",
            "srli t1, t1, 15",
            "slli t1, t1, 31",
            "or t3, t3, t1",
            "fmv.w.x {ft0}, t3",
            "j 11f",
            "10:",
            "slli t1, t1, 2",
            "add t1, {lut}, t1",
            "flw {ft0}, 0(t1)",
            "11:",
            "fmadd.s {s0}, {ft1}, {ft0}, {s0}",
            // Row 1
            "vmv.x.s t0, v5",
            "lhu t1, 32({p1})",
            "addi {p1}, {p1}, 34",
            "sub t0, t0, t2",
            "fcvt.s.w {ft1}, t0",
            "slli t3, t1, 49",
            "srli t3, t3, 49",
            "bltu t3, {c0400}, 20f",
            "bgtu t3, {c7bff}, 20f",
            "slli t3, t3, 13",
            "add t3, t3, {c3800}",
            "srli t1, t1, 15",
            "slli t1, t1, 31",
            "or t3, t3, t1",
            "fmv.w.x {ft0}, t3",
            "j 21f",
            "20:",
            "slli t1, t1, 2",
            "add t1, {lut}, t1",
            "flw {ft0}, 0(t1)",
            "21:",
            "fmadd.s {s1}, {ft1}, {ft0}, {s1}",
            // Row 2
            "vmv.x.s t0, v6",
            "lhu t1, 32({p2})",
            "addi {p2}, {p2}, 34",
            "sub t0, t0, t2",
            "fcvt.s.w {ft1}, t0",
            "slli t3, t1, 49",
            "srli t3, t3, 49",
            "bltu t3, {c0400}, 30f",
            "bgtu t3, {c7bff}, 30f",
            "slli t3, t3, 13",
            "add t3, t3, {c3800}",
            "srli t1, t1, 15",
            "slli t1, t1, 31",
            "or t3, t3, t1",
            "fmv.w.x {ft0}, t3",
            "j 31f",
            "30:",
            "slli t1, t1, 2",
            "add t1, {lut}, t1",
            "flw {ft0}, 0(t1)",
            "31:",
            "fmadd.s {s2}, {ft1}, {ft0}, {s2}",
            // Row 3
            "vmv.x.s t0, v7",
            "lhu t1, 32({p3})",
            "addi {p3}, {p3}, 34",
            "sub t0, t0, t2",
            "fcvt.s.w {ft1}, t0",
            "slli t3, t1, 49",
            "srli t3, t3, 49",
            "bltu t3, {c0400}, 40f",
            "bgtu t3, {c7bff}, 40f",
            "slli t3, t3, 13",
            "add t3, t3, {c3800}",
            "srli t1, t1, 15",
            "slli t1, t1, 31",
            "or t3, t3, t1",
            "fmv.w.x {ft0}, t3",
            "j 41f",
            "40:",
            "slli t1, t1, 2",
            "add t1, {lut}, t1",
            "flw {ft0}, 0(t1)",
            "41:",
            "fmadd.s {s3}, {ft1}, {ft0}, {s3}",
            "addi {rem}, {rem}, -1",
            "bnez {rem}, 3b",
            p0 = inout(reg) p0 => _,
            p1 = inout(reg) p1 => _,
            p2 = inout(reg) p2 => _,
            p3 = inout(reg) p3 => _,
            px = inout(reg) px => _,
            rem = inout(reg) rem => _,
            vl = in(reg) vl,
            lut = in(reg) lut_ptr,
            c0400 = in(reg) c0400,
            c7bff = in(reg) c7bff,
            c3800 = in(reg) c3800,
            s0 = inout(freg) s0,
            s1 = inout(freg) s1,
            s2 = inout(freg) s2,
            s3 = inout(freg) s3,
            ft0 = out(freg) _,
            ft1 = out(freg) _,
            out("t0") _,
            out("t1") _,
            out("t2") _,
            out("t3") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v26") _,
            options(nostack),
        );
    }
    [
        s0 * act_scale,
        s1 * act_scale,
        s2 * act_scale,
        s3 * act_scale,
    ]
}

/// 4-row packed `I2_S` RVV 1.0 kernel (`VLEN >= 256`, `vl = 32`).
/// Fuses up to 16 blocks (`2048` elements) per `e16, m2` accumulator flush, using
/// unsigned-code `vwmaccsu.vv` plus a single activation-sum subtraction per super-block
/// (eliminating all `vadd.vi -1` ops) and Zicbop `prefetch.r` hints.
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[expect(
    clippy::too_many_lines,
    reason = "4-row packed I2_S RVV 1.0 inline asm kernel with super-block reduction deferral"
)]
#[inline]
fn dot_i2_s_4row_rvv(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act: &[i8],
    blocks_per_row: usize,
) -> [i32; 4] {
    let mut totals = [0_i32; 4];
    let mut blk = 0_usize;
    while blk < blocks_per_row {
        let chunk_blks = (blocks_per_row - blk).min(16);
        let mut partial = [0_i32; 4];
        let p0 = r0[blk * 32..].as_ptr();
        let p1 = r1[blk * 32..].as_ptr();
        let p2 = r2[blk * 32..].as_ptr();
        let p3 = r3[blk * 32..].as_ptr();
        let px = act[blk * 128..].as_ptr();
        let rem = chunk_blks;
        let pout = partial.as_mut_ptr();
        let vl: usize = 32;
        // SAFETY: Caller verified `has_vlen_at_least_256()` so `VLMAX(e8, m1) >= 32` and
        // `VLMAX(e16, m2) >= 32`. `chunk_blks <= 16` guarantees per-lane `i16` sums never exceed
        // `16 * 4 * 3 * 128 = 24,576 < 32,767` (and `xsum <= 16 * 4 * 128 = 8,192 < 32,767`).
        // All vector register groups are disjoint and `v0` is untouched.
        // `ori zero, rs, 129` is RV64 Zicbop `prefetch.r 128(rs)` (safe no-op if absent).
        unsafe {
            core::arch::asm!(
                "vsetvli zero, {vl}, e16, m2, ta, ma",
                "vmv.v.i v2, 0",
                "vmv.v.i v8, 0",
                "vmv.v.i v10, 0",
                "vmv.v.i v12, 0",
                "vmv.v.i v14, 0",
                "2:",
                "vsetvli zero, {vl}, e8, m1, ta, ma",
                "vle8.v v16, ({p0})",
                "vle8.v v17, ({p1})",
                "vle8.v v18, ({p2})",
                "vle8.v v19, ({p3})",
                // shift = 6 (elements 0..32)
                "vle8.v v24, ({px})",
                "addi {px}, {px}, 32",
                "vwadd.wv v2, v2, v24",
                "vsrl.vi v20, v16, 6",
                "vsrl.vi v21, v17, 6",
                "vsrl.vi v22, v18, 6",
                "vsrl.vi v23, v19, 6",
                "vwmaccsu.vv v8, v24, v20",
                "vwmaccsu.vv v10, v24, v21",
                "vwmaccsu.vv v12, v24, v22",
                "vwmaccsu.vv v14, v24, v23",
                // shift = 4 (elements 32..64)
                "vle8.v v24, ({px})",
                "addi {px}, {px}, 32",
                "vwadd.wv v2, v2, v24",
                "vsrl.vi v20, v16, 4",
                "vsrl.vi v21, v17, 4",
                "vsrl.vi v22, v18, 4",
                "vsrl.vi v23, v19, 4",
                "vand.vi v20, v20, 3",
                "vand.vi v21, v21, 3",
                "vand.vi v22, v22, 3",
                "vand.vi v23, v23, 3",
                "vwmaccsu.vv v8, v24, v20",
                "vwmaccsu.vv v10, v24, v21",
                "vwmaccsu.vv v12, v24, v22",
                "vwmaccsu.vv v14, v24, v23",
                // shift = 2 (elements 64..96)
                "vle8.v v24, ({px})",
                "addi {px}, {px}, 32",
                "vwadd.wv v2, v2, v24",
                "vsrl.vi v20, v16, 2",
                "vsrl.vi v21, v17, 2",
                "vsrl.vi v22, v18, 2",
                "vsrl.vi v23, v19, 2",
                "vand.vi v20, v20, 3",
                "vand.vi v21, v21, 3",
                "vand.vi v22, v22, 3",
                "vand.vi v23, v23, 3",
                "vwmaccsu.vv v8, v24, v20",
                "vwmaccsu.vv v10, v24, v21",
                "vwmaccsu.vv v12, v24, v22",
                "vwmaccsu.vv v14, v24, v23",
                // shift = 0 (elements 96..128)
                "vle8.v v24, ({px})",
                "addi {px}, {px}, 32",
                "vwadd.wv v2, v2, v24",
                "vand.vi v20, v16, 3",
                "vand.vi v21, v17, 3",
                "vand.vi v22, v18, 3",
                "vand.vi v23, v19, 3",
                "vwmaccsu.vv v8, v24, v20",
                "vwmaccsu.vv v10, v24, v21",
                "vwmaccsu.vv v12, v24, v22",
                "vwmaccsu.vv v14, v24, v23",
                "addi {p0}, {p0}, 32",
                "addi {p1}, {p1}, 32",
                "addi {p2}, {p2}, 32",
                "addi {p3}, {p3}, 32",
                "addi {rem}, {rem}, -1",
                "bnez {rem}, 2b",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.v.i v4, 0",
                "vmv.v.i v5, 0",
                "vmv.v.i v6, 0",
                "vmv.v.i v7, 0",
                "vmv.v.i v26, 0",
                "vsetvli zero, {vl}, e16, m2, ta, ma",
                "vwredsum.vs v4, v8, v4",
                "vwredsum.vs v5, v10, v5",
                "vwredsum.vs v6, v12, v6",
                "vwredsum.vs v7, v14, v7",
                "vwredsum.vs v26, v2, v26",
                "vsetivli zero, 1, e32, m1, ta, ma",
                "vmv.x.s t1, v26",
                "vmv.x.s t0, v4",
                "sub t0, t0, t1",
                "sw t0, 0({pout})",
                "vmv.x.s t0, v5",
                "sub t0, t0, t1",
                "sw t0, 4({pout})",
                "vmv.x.s t0, v6",
                "sub t0, t0, t1",
                "sw t0, 8({pout})",
                "vmv.x.s t0, v7",
                "sub t0, t0, t1",
                "sw t0, 12({pout})",
                p0 = inout(reg) p0 => _,
                p1 = inout(reg) p1 => _,
                p2 = inout(reg) p2 => _,
                p3 = inout(reg) p3 => _,
                px = inout(reg) px => _,
                rem = inout(reg) rem => _,
                pout = in(reg) pout,
                vl = in(reg) vl,
                out("t0") _,
                out("t1") _,
                out("v2") _,
                out("v3") _,
                out("v4") _,
                out("v5") _,
                out("v6") _,
                out("v7") _,
                out("v8") _,
                out("v9") _,
                out("v10") _,
                out("v11") _,
                out("v12") _,
                out("v13") _,
                out("v14") _,
                out("v15") _,
                out("v16") _,
                out("v17") _,
                out("v18") _,
                out("v19") _,
                out("v20") _,
                out("v21") _,
                out("v22") _,
                out("v23") _,
                out("v24") _,
                out("v26") _,
                options(nostack),
            );
        }
        for i in 0..4 {
            totals[i] += partial[i];
        }
        blk += chunk_blks;
    }
    totals
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn sdot_i8x16_bitnet(
    mut acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::int8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    // SAFETY: Caller ensures `dotprod` feature is enabled.
    unsafe {
        core::arch::asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(nomem, nostack, pure),
        );
    }
    acc
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_tq2_0_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act_i8: &[i8],
    blocks_per_row: usize,
    lut: &[f32; 65_536],
    act_scale: f32,
) -> [f32; 4] {
    use core::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
    };
    // SAFETY: Caller ensures each row holds `blocks_per_row * 66` bytes and `act_i8` holds `blocks_per_row * 256` bytes.
    unsafe {
        let mask3 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut sum0 = 0.0_f32;
        let mut sum1 = 0.0_f32;
        let mut sum2 = 0.0_f32;
        let mut sum3 = 0.0_f32;
        let pr = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
        for blk in 0..blocks_per_row {
            let boff = blk * 66;
            let px_blk = act_i8.as_ptr().add(blk * 256);
            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);
            for half in 0..2_usize {
                let hoff = boff + half * 32;
                let px = px_blk.add(half * 128);
                macro_rules! step_half_part {
                    ($p_off:expr, $x_off:expr) => {{
                        let x0 = vld1q_s8(px.add($x_off));
                        let x1 = vld1q_s8(px.add($x_off + 32));
                        let x2 = vld1q_s8(px.add($x_off + 64));
                        let x3 = vld1q_s8(px.add($x_off + 96));
                        macro_rules! acc_row {
                            ($acc:expr, $ptr:expr) => {{
                                let q = vld1q_u8($ptr.add(hoff + $p_off));
                                let w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask3)), one);
                                let w1 = vsubq_s8(
                                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q), mask3)),
                                    one,
                                );
                                let w2 = vsubq_s8(
                                    vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q), mask3)),
                                    one,
                                );
                                let w3 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q)), one);
                                let t = sdot_i8x16_bitnet($acc, w0, x0);
                                let t = sdot_i8x16_bitnet(t, w1, x1);
                                let t = sdot_i8x16_bitnet(t, w2, x2);
                                sdot_i8x16_bitnet(t, w3, x3)
                            }};
                        }
                        a0 = acc_row!(a0, pr[0]);
                        a1 = acc_row!(a1, pr[1]);
                        a2 = acc_row!(a2, pr[2]);
                        a3 = acc_row!(a3, pr[3]);
                    }};
                }
                step_half_part!(0, 0);
                step_half_part!(16, 16);
            }
            let d0 = lut[usize::from(u16::from_le_bytes([
                *pr[0].add(boff + 64),
                *pr[0].add(boff + 65),
            ]))] * act_scale;
            let d1 = lut[usize::from(u16::from_le_bytes([
                *pr[1].add(boff + 64),
                *pr[1].add(boff + 65),
            ]))] * act_scale;
            let d2 = lut[usize::from(u16::from_le_bytes([
                *pr[2].add(boff + 64),
                *pr[2].add(boff + 65),
            ]))] * act_scale;
            let d3 = lut[usize::from(u16::from_le_bytes([
                *pr[3].add(boff + 64),
                *pr[3].add(boff + 65),
            ]))] * act_scale;
            let dot0 = vaddvq_s32(a0);
            let dot1 = vaddvq_s32(a1);
            let dot2 = vaddvq_s32(a2);
            let dot3 = vaddvq_s32(a3);
            #[expect(
                clippy::cast_precision_loss,
                reason = "256-element int32 block sum fits safely in f32 mantissa"
            )]
            {
                sum0 += (dot0 as f32) * d0;
                sum1 += (dot1 as f32) * d1;
                sum2 += (dot2 as f32) * d2;
                sum3 += (dot3 as f32) * d3;
            }
        }
        [sum0, sum1, sum2, sum3]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_tq2_0_1row_sdot(
    row: &[u8],
    act_i8: &[i8],
    blocks_per_row: usize,
    lut: &[f32; 65_536],
    act_scale: f32,
) -> f32 {
    use core::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
    };
    // SAFETY: Caller ensures `row` holds `blocks_per_row * 66` bytes and `act_i8` holds `blocks_per_row * 256` bytes.
    unsafe {
        let mask3 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut sum = 0.0_f32;
        let pr = row.as_ptr();
        for blk in 0..blocks_per_row {
            let boff = blk * 66;
            let px_blk = act_i8.as_ptr().add(blk * 256);
            let mut a = vdupq_n_s32(0);
            for half in 0..2_usize {
                let hoff = boff + half * 32;
                let px = px_blk.add(half * 128);
                for (p_off, x_off) in [(0_usize, 0_usize), (16_usize, 16_usize)] {
                    let q = vld1q_u8(pr.add(hoff + p_off));
                    a = sdot_i8x16_bitnet(
                        a,
                        vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask3)), one),
                        vld1q_s8(px.add(x_off)),
                    );
                    a = sdot_i8x16_bitnet(
                        a,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q), mask3)),
                            one,
                        ),
                        vld1q_s8(px.add(x_off + 32)),
                    );
                    a = sdot_i8x16_bitnet(
                        a,
                        vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q), mask3)),
                            one,
                        ),
                        vld1q_s8(px.add(x_off + 64)),
                    );
                    a = sdot_i8x16_bitnet(
                        a,
                        vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q)), one),
                        vld1q_s8(px.add(x_off + 96)),
                    );
                }
            }
            let d = lut[usize::from(u16::from_le_bytes([*pr.add(boff + 64), *pr.add(boff + 65)]))]
                * act_scale;
            let dot = vaddvq_s32(a);
            #[expect(
                clippy::cast_precision_loss,
                reason = "256-element int32 block sum fits safely in f32 mantissa"
            )]
            {
                sum += (dot as f32) * d;
            }
        }
        sum
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i2_s_4row_sdot(
    r0: &[u8],
    r1: &[u8],
    r2: &[u8],
    r3: &[u8],
    act_i8: &[i8],
    blocks_per_row: usize,
) -> [i32; 4] {
    use core::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
    };
    // SAFETY: Caller ensures rows hold `blocks_per_row * 32` bytes and `act_i8` holds `blocks_per_row * 128` bytes.
    unsafe {
        let mask3 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        let pr = [r0.as_ptr(), r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
        for blk in 0..blocks_per_row {
            let boff = blk * 32;
            let px = act_i8.as_ptr().add(blk * 128);
            for (p_off, x_off) in [(0_usize, 0_usize), (16_usize, 16_usize)] {
                let x0 = vld1q_s8(px.add(x_off));
                let x1 = vld1q_s8(px.add(x_off + 32));
                let x2 = vld1q_s8(px.add(x_off + 64));
                let x3 = vld1q_s8(px.add(x_off + 96));
                macro_rules! acc_row {
                    ($acc:expr, $ptr:expr) => {{
                        let q = vld1q_u8($ptr.add(boff + p_off));
                        let w0 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q)), one);
                        let w1 = vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q), mask3)),
                            one,
                        );
                        let w2 = vsubq_s8(
                            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q), mask3)),
                            one,
                        );
                        let w3 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask3)), one);
                        let t = sdot_i8x16_bitnet($acc, w0, x0);
                        let t = sdot_i8x16_bitnet(t, w1, x1);
                        let t = sdot_i8x16_bitnet(t, w2, x2);
                        sdot_i8x16_bitnet(t, w3, x3)
                    }};
                }
                a0 = acc_row!(a0, pr[0]);
                a1 = acc_row!(a1, pr[1]);
                a2 = acc_row!(a2, pr[2]);
                a3 = acc_row!(a3, pr[3]);
            }
        }
        [
            vaddvq_s32(a0),
            vaddvq_s32(a1),
            vaddvq_s32(a2),
            vaddvq_s32(a3),
        ]
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_i2_s_1row_sdot(row: &[u8], act_i8: &[i8], blocks_per_row: usize) -> i32 {
    use core::arch::aarch64::{
        vaddvq_s32, vandq_u8, vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vld1q_s8, vld1q_u8,
        vreinterpretq_s8_u8, vshrq_n_u8, vsubq_s8,
    };
    // SAFETY: Caller ensures row holds `blocks_per_row * 32` bytes and `act_i8` holds `blocks_per_row * 128` bytes.
    unsafe {
        let mask3 = vdupq_n_u8(0x03);
        let one = vdupq_n_s8(1);
        let mut a = vdupq_n_s32(0);
        let pr = row.as_ptr();
        for blk in 0..blocks_per_row {
            let boff = blk * 32;
            let px = act_i8.as_ptr().add(blk * 128);
            for (p_off, x_off) in [(0_usize, 0_usize), (16_usize, 16_usize)] {
                let q = vld1q_u8(pr.add(boff + p_off));
                a = sdot_i8x16_bitnet(
                    a,
                    vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<6>(q)), one),
                    vld1q_s8(px.add(x_off)),
                );
                a = sdot_i8x16_bitnet(
                    a,
                    vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(q), mask3)),
                        one,
                    ),
                    vld1q_s8(px.add(x_off + 32)),
                );
                a = sdot_i8x16_bitnet(
                    a,
                    vsubq_s8(
                        vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(q), mask3)),
                        one,
                    ),
                    vld1q_s8(px.add(x_off + 64)),
                );
                a = sdot_i8x16_bitnet(
                    a,
                    vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, mask3)), one),
                    vld1q_s8(px.add(x_off + 96)),
                );
            }
        }
        vaddvq_s32(a)
    }
}

pub(crate) fn eval_tq2_0_packed_rows(
    out_chunk: &mut [f32],
    packed_rows: &[u8],
    row_bytes: usize,
    row_offset: usize,
    blocks_per_row: usize,
    act_i8: &[i8],
    act_scale: f32,
) {
    let lut = f16_lm_head_lut();
    let count = out_chunk.len();
    let mut r_local = 0_usize;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        while r_local + 4 <= count {
            let base = (row_offset + r_local) * row_bytes;
            // SAFETY: `dotprod` detected above; row offsets validated by caller.
            let sums = unsafe {
                dot_tq2_0_4row_sdot(
                    &packed_rows[base..base + row_bytes],
                    &packed_rows[base + row_bytes..base + 2 * row_bytes],
                    &packed_rows[base + 2 * row_bytes..base + 3 * row_bytes],
                    &packed_rows[base + 3 * row_bytes..base + 4 * row_bytes],
                    act_i8,
                    blocks_per_row,
                    lut,
                    act_scale,
                )
            };
            out_chunk[r_local..r_local + 4].copy_from_slice(&sums);
            r_local += 4;
        }
        while r_local < count {
            let base = (row_offset + r_local) * row_bytes;
            // SAFETY: `dotprod` detected above; row offset validated by caller.
            out_chunk[r_local] = unsafe {
                dot_tq2_0_1row_sdot(
                    &packed_rows[base..base + row_bytes],
                    act_i8,
                    blocks_per_row,
                    lut,
                    act_scale,
                )
            };
            r_local += 1;
        }
        return;
    }

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if has_vlen_at_least_256() {
        while r_local + 4 <= count {
            let base = (row_offset + r_local) * row_bytes;
            let sums = dot_tq2_0_4row_rvv(
                &packed_rows[base..base + row_bytes],
                &packed_rows[base + row_bytes..base + 2 * row_bytes],
                &packed_rows[base + 2 * row_bytes..base + 3 * row_bytes],
                &packed_rows[base + 3 * row_bytes..base + 4 * row_bytes],
                act_i8,
                blocks_per_row,
                lut,
                act_scale,
            );
            out_chunk[r_local..r_local + 4].copy_from_slice(&sums);
            r_local += 4;
        }
    }

    while r_local < count {
        let base = (row_offset + r_local) * row_bytes;
        let row = &packed_rows[base..base + row_bytes];
        let mut sum = 0.0_f32;
        for blk in 0..blocks_per_row {
            let boff = blk * 66;
            let b = &row[boff..boff + 66];
            let dot = dot_tq2_0_block_packed_scalar(b, &act_i8[blk * 256..(blk + 1) * 256]);
            let d = lut[usize::from(u16::from_le_bytes([b[64], b[65]]))];
            #[expect(
                clippy::cast_precision_loss,
                reason = "256-element int32 block sum fits safely in f32 mantissa"
            )]
            {
                sum += (dot as f32) * (d * act_scale);
            }
        }
        out_chunk[r_local] = sum;
        r_local += 1;
    }
}

pub(crate) fn eval_i2_s_packed_rows(
    out_chunk: &mut [f32],
    packed_rows: &[u8],
    row_bytes: usize,
    row_offset: usize,
    blocks_per_row: usize,
    act_i8: &[i8],
    combined_scale: f32,
) {
    let count = out_chunk.len();
    let mut r_local = 0_usize;

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        while r_local + 4 <= count {
            let base = (row_offset + r_local) * row_bytes;
            // SAFETY: `dotprod` detected above; row offsets validated by caller.
            let dots = unsafe {
                dot_i2_s_4row_sdot(
                    &packed_rows[base..base + row_bytes],
                    &packed_rows[base + row_bytes..base + 2 * row_bytes],
                    &packed_rows[base + 2 * row_bytes..base + 3 * row_bytes],
                    &packed_rows[base + 3 * row_bytes..base + 4 * row_bytes],
                    act_i8,
                    blocks_per_row,
                )
            };
            for j in 0..4 {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "row int32 ternary dot product scales accurately in f32"
                )]
                {
                    out_chunk[r_local + j] = (dots[j] as f32) * combined_scale;
                }
            }
            r_local += 4;
        }
        while r_local < count {
            let base = (row_offset + r_local) * row_bytes;
            // SAFETY: `dotprod` detected above; row offset validated by caller.
            let dot = unsafe {
                dot_i2_s_1row_sdot(&packed_rows[base..base + row_bytes], act_i8, blocks_per_row)
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "row int32 ternary dot product scales accurately in f32"
            )]
            {
                out_chunk[r_local] = (dot as f32) * combined_scale;
            }
            r_local += 1;
        }
        return;
    }

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    if has_vlen_at_least_256() {
        while r_local + 4 <= count {
            let base = (row_offset + r_local) * row_bytes;
            let dots = dot_i2_s_4row_rvv(
                &packed_rows[base..base + row_bytes],
                &packed_rows[base + row_bytes..base + 2 * row_bytes],
                &packed_rows[base + 2 * row_bytes..base + 3 * row_bytes],
                &packed_rows[base + 3 * row_bytes..base + 4 * row_bytes],
                act_i8,
                blocks_per_row,
            );
            for j in 0..4 {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "row int32 ternary dot product scales accurately in f32"
                )]
                {
                    out_chunk[r_local + j] = (dots[j] as f32) * combined_scale;
                }
            }
            r_local += 4;
        }
    }

    while r_local < count {
        let base = (row_offset + r_local) * row_bytes;
        let dot = dot_i2_s_row_packed_scalar(
            &packed_rows[base..base + row_bytes],
            act_i8,
            blocks_per_row,
        );
        #[expect(
            clippy::cast_precision_loss,
            reason = "row int32 ternary dot product scales accurately in f32"
        )]
        {
            out_chunk[r_local] = (dot as f32) * combined_scale;
        }
        r_local += 1;
    }
}

pub(crate) fn extract_i2s_trailer(
    raw: &[u8],
    payload_bytes: usize,
    view: &TensorView<'_>,
) -> Result<f32, K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        if raw.len() < payload_bytes + 32 {
            return Err(K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: raw.len(),
                reason: "I2_S buffer missing 32-byte trailer scale".to_owned(),
            });
        }
        Ok(read_i2_s_trailer_scale(&raw[payload_bytes..]))
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        BitNetRecipe::extract_i2s_scale(raw, payload_bytes, view)
    }
}

pub(crate) fn unpack_source_block(
    quant: QuantType,
    block_raw: &[u8],
    i2_s_scale: f32,
    w_out: &mut [i8],
) -> Result<f32, K3Error> {
    match quant {
        QuantType::TQ1_0 => {
            let blk: &[u8; 54] = block_raw
                .try_into()
                .map_err(|_| K3Error::TensorBoundsError {
                    tensor_name: "TQ1_0".to_owned(),
                    offset: 0,
                    byte_len: block_raw.len(),
                    buffer_len: 54,
                    reason: "invalid TQ1_0 block byte length".to_owned(),
                })?;
            let dst: &mut [i8; 256] = w_out.try_into().expect("256-element TQ1_0 slice");
            #[cfg(feature = "with-kernels")]
            {
                Ok(unpack_tq1_0_block_i8(blk, dst))
            }
            #[cfg(not(feature = "with-kernels"))]
            {
                Ok(BitNetRecipe::unpack_tq1_0_block_i8(blk, dst))
            }
        }
        QuantType::TQ2_0 => {
            let blk: &[u8; 66] = block_raw
                .try_into()
                .map_err(|_| K3Error::TensorBoundsError {
                    tensor_name: "TQ2_0".to_owned(),
                    offset: 0,
                    byte_len: block_raw.len(),
                    buffer_len: 66,
                    reason: "invalid TQ2_0 block byte length".to_owned(),
                })?;
            let dst: &mut [i8; 256] = w_out.try_into().expect("256-element TQ2_0 slice");
            #[cfg(feature = "with-kernels")]
            {
                Ok(unpack_tq2_0_block_i8(blk, dst))
            }
            #[cfg(not(feature = "with-kernels"))]
            {
                Ok(BitNetRecipe::unpack_tq2_0_block_i8(blk, dst))
            }
        }
        QuantType::I2_S => {
            let blk: &[u8; 32] = block_raw
                .try_into()
                .map_err(|_| K3Error::TensorBoundsError {
                    tensor_name: "I2_S".to_owned(),
                    offset: 0,
                    byte_len: block_raw.len(),
                    buffer_len: 32,
                    reason: "invalid I2_S block byte length".to_owned(),
                })?;
            let dst: &mut [i8; 128] = w_out.try_into().expect("128-element I2_S slice");
            #[cfg(feature = "with-kernels")]
            unpack_i2_s_block_i8(blk, dst);
            #[cfg(not(feature = "with-kernels"))]
            BitNetRecipe::unpack_i2s_block_i8(blk, dst);
            Ok(i2_s_scale)
        }
        QuantType::Q8_0 => {
            let scale = BitNetRecipe::convert_f16(u16::from_le_bytes([block_raw[0], block_raw[1]]));
            #[expect(
                clippy::cast_possible_wrap,
                reason = "Q8_0 payload stores signed i8 values"
            )]
            for (dst, &q) in w_out.iter_mut().zip(&block_raw[2..34]) {
                *dst = q as i8;
            }
            Ok(scale)
        }
        _ => Err(K3Error::TensorBoundsError {
            tensor_name: "unpack_source_block".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: 0,
            reason: format!("unsupported block quant {quant:?}"),
        }),
    }
}

/// Eagerly-initialized `256 KiB` F16 -> finite f32 lookup table for branchless LM-head decoding.
fn f16_lm_head_lut() -> &'static [f32; 65536] {
    static F16_LM_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    F16_LM_LUT.get_or_init(|| {
        let mut lut = vec![0.0_f32; 65536].into_boxed_slice();
        for (bits, slot) in lut.iter_mut().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "index in 0..65536 fits in u16"
            )]
            {
                *slot = BitNetRecipe::convert_f16(bits as u16);
            }
        }
        lut.try_into().expect("65536-entry F16 LUT")
    })
}

/// Pure baseline RVV 1.0 (`+v`, no `Zvfh` required) 4-row `F16` dot product.
/// Uses full `e16,m2 -> e32,m4` vector width (`vl = 128` on `VLEN = 1024`, `vl = 32` on
/// `VLEN = 256`) with 100% branchless magic-bias IEEE-754 binary16 decode (zero `vcpop.m`,
/// zero branches, zero LUT). Matches `BitNetRecipe::convert_f16` bit-for-bit (`0.0` for
/// `±inf`/`NaN` with `with-kernels`, `±0.0625` without).
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "4-row branchless full-width RVV 1.0 F16->F32 dot-product kernel with explicit clobbers"
)]
fn dot_4row_f16_rvv(w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16], x: &[f32]) -> [f32; 4] {
    let rem = x.len();
    if rem == 0 {
        return [0.0_f32; 4];
    }
    debug_assert!(w0.len() >= rem && w1.len() >= rem && w2.len() >= rem && w3.len() >= rem);
    let pw0 = w0.as_ptr();
    let pw1 = w1.as_ptr();
    let pw2 = w2.as_ptr();
    let pw3 = w3.as_ptr();
    let px = x.as_ptr();
    let abs_mask: usize = 0x7FFF;
    let sub_limit: usize = 0x0400;
    let max_normal: usize = 0x7BFF;
    let exp_bias: usize = 0x3800_0000;
    let sub_bias: usize = 0x0080_0000;
    #[cfg(not(feature = "with-kernels"))]
    let clamped_val: usize = 0x3D80_0000;
    #[cfg(feature = "with-kernels")]
    let clamped_val: usize = 0x0000_0000;
    let f2m14: f32 = 1.0_f32 / 16_384.0_f32;
    let d0: f32;
    let d1: f32;
    let d2: f32;
    let d3: f32;
    // SAFETY: Caller guarantees `w0..w3` hold `>= rem` `u16` elements and `x` holds `>= rem`
    // `f32` elements. All `m4` groups (`v4:7`, `v8:11`, `v12:15`, `v16:19`, `v20:23`, `v24:27`,
    // `v28:31`) are %4-aligned and disjoint from mask registers `v0..v1`. Accumulators are
    // zeroed across full `VLMAX` and accumulated with `tu, mu`.
    unsafe {
        #[cfg(feature = "with-kernels")]
        core::arch::asm!(
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vmv.v.i v12, 0",
            "vmv.v.i v16, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v24, 0",
            "2:",
            // --- row 0 + load shared x ---
            "vsetvli {vl}, {rem}, e16, m2, ta, ma",
            "vle16.v v4, ({pw0})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vle32.v v28, ({px})",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vor.vv v8, v8, v4",
            "vmv1r.v v0, v1",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v12, v28, v8",
            // --- row 1 ---
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw1})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vor.vv v8, v8, v4",
            "vmv1r.v v0, v1",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v16, v28, v8",
            // --- row 2 ---
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw2})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vor.vv v8, v8, v4",
            "vmv1r.v v0, v1",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v20, v28, v8",
            // --- row 3 ---
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw3})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vor.vv v8, v8, v4",
            "vmv1r.v v0, v1",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v24, v28, v8",
            "slli {step}, {vl}, 1",
            "add {pw0}, {pw0}, {step}",
            "add {pw1}, {pw1}, {step}",
            "add {pw2}, {pw2}, {step}",
            "add {pw3}, {pw3}, {step}",
            "slli {step}, {step}, 1",
            "add {px}, {px}, {step}",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v12, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d0}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v16, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d1}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v20, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d2}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v24, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d3}, v0",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px => _,
            rem = inout(reg) rem => _,
            vl = out(reg) _,
            step = out(reg) _,
            c7fff = in(reg) abs_mask,
            c0400 = in(reg) sub_limit,
            c7bff = in(reg) max_normal,
            c3800 = in(reg) exp_bias,
            c0080 = in(reg) sub_bias,
            f2m14 = in(freg) f2m14,
            d0 = out(freg) d0,
            d1 = out(freg) d1,
            d2 = out(freg) d2,
            d3 = out(freg) d3,
            out("v0") _,
            out("v1") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
        #[cfg(not(feature = "with-kernels"))]
        core::arch::asm!(
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vmv.v.i v12, 0",
            "vmv.v.i v16, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v24, 0",
            "2:",
            // --- row 0 + load shared x ---
            "vsetvli {vl}, {rem}, e16, m2, ta, ma",
            "vle16.v v4, ({pw0})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vle32.v v28, ({px})",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vmv1r.v v0, v1",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vor.vv v8, v8, v4",
            "vfmacc.vv v12, v28, v8",
            // --- row 1 ---
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw1})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vmv1r.v v0, v1",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vor.vv v8, v8, v4",
            "vfmacc.vv v16, v28, v8",
            // --- row 2 ---
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw2})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vmv1r.v v0, v1",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vor.vv v8, v8, v4",
            "vfmacc.vv v20, v28, v8",
            // --- row 3 ---
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw3})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsrl.vi v4, v8, 15",
            "vsll.vi v4, v4, 31",
            "vand.vx v8, v8, {c7fff}",
            "vmsltu.vx v0, v8, {c0400}",
            "vmsgtu.vx v1, v8, {c7bff}",
            "vsll.vi v8, v8, 13",
            "vadd.vx v8, v8, {c3800}",
            "vadd.vx v8, v8, {c0080}, v0.t",
            "vfsub.vf v8, v8, {f2m14}, v0.t",
            "vmv1r.v v0, v1",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vor.vv v8, v8, v4",
            "vfmacc.vv v24, v28, v8",
            "slli {step}, {vl}, 1",
            "add {pw0}, {pw0}, {step}",
            "add {pw1}, {pw1}, {step}",
            "add {pw2}, {pw2}, {step}",
            "add {pw3}, {pw3}, {step}",
            "slli {step}, {step}, 1",
            "add {px}, {px}, {step}",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v12, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d0}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v16, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d1}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v20, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d2}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v24, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d3}, v0",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px => _,
            rem = inout(reg) rem => _,
            vl = out(reg) _,
            step = out(reg) _,
            c7fff = in(reg) abs_mask,
            c0400 = in(reg) sub_limit,
            c7bff = in(reg) max_normal,
            c3800 = in(reg) exp_bias,
            c0080 = in(reg) sub_bias,
            c3d80 = in(reg) clamped_val,
            f2m14 = in(freg) f2m14,
            d0 = out(freg) d0,
            d1 = out(freg) d1,
            d2 = out(freg) d2,
            d3 = out(freg) d3,
            out("v0") _,
            out("v1") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
    }
    let _ = clamped_val;
    [d0, d1, d2, d3]
}

/// Pure baseline RVV 1.0 (`+v`) branchless full-width (`e16,m2 -> e32,m4`) 4-row `BF16` dot
/// product with exact `exp == 0xFF` sanitization (`0.0` with `with-kernels`, `±0.0625` without).
#[cfg(all(target_arch = "riscv64", not(miri)))]
#[inline]
#[expect(
    clippy::too_many_lines,
    reason = "4-row branchless full-width RVV 1.0 BF16->F32 dot-product kernel with explicit clobbers"
)]
fn dot_4row_bf16_rvv(w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16], x: &[f32]) -> [f32; 4] {
    let rem = x.len();
    if rem == 0 {
        return [0.0_f32; 4];
    }
    debug_assert!(w0.len() >= rem && w1.len() >= rem && w2.len() >= rem && w3.len() >= rem);
    let pw0 = w0.as_ptr();
    let pw1 = w1.as_ptr();
    let pw2 = w2.as_ptr();
    let pw3 = w3.as_ptr();
    let px = x.as_ptr();
    let c00ff: usize = 0x00FF;
    #[cfg(not(feature = "with-kernels"))]
    let c3d80: usize = 0x3D80_0000;
    let d0: f32;
    let d1: f32;
    let d2: f32;
    let d3: f32;
    // SAFETY: Same register/alignment invariants as `dot_4row_f16_rvv`.
    unsafe {
        #[cfg(feature = "with-kernels")]
        core::arch::asm!(
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vmv.v.i v12, 0",
            "vmv.v.i v16, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v24, 0",
            "2:",
            "vsetvli {vl}, {rem}, e16, m2, ta, ma",
            "vle16.v v4, ({pw0})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vle32.v v28, ({px})",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v12, v28, v8",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw1})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v16, v28, v8",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw2})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v20, v28, v8",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw3})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vmerge.vim v8, v8, 0, v0",
            "vfmacc.vv v24, v28, v8",
            "slli {step}, {vl}, 1",
            "add {pw0}, {pw0}, {step}",
            "add {pw1}, {pw1}, {step}",
            "add {pw2}, {pw2}, {step}",
            "add {pw3}, {pw3}, {step}",
            "slli {step}, {step}, 1",
            "add {px}, {px}, {step}",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v12, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d0}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v16, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d1}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v20, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d2}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v24, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d3}, v0",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px => _,
            rem = inout(reg) rem => _,
            vl = out(reg) _,
            step = out(reg) _,
            c00ff = in(reg) c00ff,
            d0 = out(freg) d0,
            d1 = out(freg) d1,
            d2 = out(freg) d2,
            d3 = out(freg) d3,
            out("v0") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
        #[cfg(not(feature = "with-kernels"))]
        core::arch::asm!(
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vmv.v.i v12, 0",
            "vmv.v.i v16, 0",
            "vmv.v.i v20, 0",
            "vmv.v.i v24, 0",
            "2:",
            "vsetvli {vl}, {rem}, e16, m2, ta, ma",
            "vle16.v v4, ({pw0})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vle32.v v28, ({px})",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vsrl.vi v4, v8, 31",
            "vsll.vi v4, v4, 31",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vfmacc.vv v12, v28, v8",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw1})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vsrl.vi v4, v8, 31",
            "vsll.vi v4, v4, 31",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vfmacc.vv v16, v28, v8",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw2})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vsrl.vi v4, v8, 31",
            "vsll.vi v4, v4, 31",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vfmacc.vv v20, v28, v8",
            "vsetvli zero, {vl}, e16, m2, ta, ma",
            "vle16.v v4, ({pw3})",
            "vsetvli zero, {vl}, e32, m4, tu, mu",
            "vzext.vf2 v8, v4",
            "vsll.vi v8, v8, 16",
            "vsll.vi v4, v8, 1",
            "vsrl.vi v4, v4, 24",
            "vmseq.vx v0, v4, {c00ff}",
            "vsrl.vi v4, v8, 31",
            "vsll.vi v4, v4, 31",
            "vor.vx v8, v4, {c3d80}, v0.t",
            "vfmacc.vv v24, v28, v8",
            "slli {step}, {vl}, 1",
            "add {pw0}, {pw0}, {step}",
            "add {pw1}, {pw1}, {step}",
            "add {pw2}, {pw2}, {step}",
            "add {pw3}, {pw3}, {step}",
            "slli {step}, {step}, 1",
            "add {px}, {px}, {step}",
            "sub {rem}, {rem}, {vl}",
            "bnez {rem}, 2b",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v12, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d0}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v16, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d1}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v20, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d2}, v0",
            "vmv.v.i v0, 0",
            "vsetvli {vl}, zero, e32, m4, ta, ma",
            "vfredusum.vs v0, v24, v0",
            "vsetivli zero, 1, e32, m1, ta, ma",
            "vfmv.f.s {d3}, v0",
            pw0 = inout(reg) pw0 => _,
            pw1 = inout(reg) pw1 => _,
            pw2 = inout(reg) pw2 => _,
            pw3 = inout(reg) pw3 => _,
            px = inout(reg) px => _,
            rem = inout(reg) rem => _,
            vl = out(reg) _,
            step = out(reg) _,
            c00ff = in(reg) c00ff,
            c3d80 = in(reg) c3d80,
            d0 = out(freg) d0,
            d1 = out(freg) d1,
            d2 = out(freg) d2,
            d3 = out(freg) d3,
            out("v0") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            out("v10") _,
            out("v11") _,
            out("v12") _,
            out("v13") _,
            out("v14") _,
            out("v15") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
    }
    [d0, d1, d2, d3]
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
#[inline]
unsafe fn f16_to_f32_bitnet_neon(
    bits: core::arch::aarch64::uint16x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{
        vabsq_f32, vandq_u32, vbslq_f32, vceqq_u32, vcleq_f32, vdupq_n_f32, vdupq_n_u32, vorrq_u32,
        vreinterpretq_f32_u32, vshll_n_u16, vshrq_n_u32,
    };
    let val: core::arch::aarch64::float32x4_t;
    // SAFETY: Caller verified `fp16` support; `fcvtl` widens 4x IEEE `f16` lanes to `f32`.
    unsafe {
        core::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            out = out(vreg) val,
            inp = in(vreg) bits,
            options(nomem, nostack, pure),
        );
    }
    let finite = vcleq_f32(vabsq_f32(val), vdupq_n_f32(f32::MAX));
    #[cfg(feature = "with-kernels")]
    {
        let _ = (
            vshll_n_u16::<1>,
            vshrq_n_u32::<1>,
            vandq_u32,
            vceqq_u32,
            vorrq_u32,
            vreinterpretq_f32_u32,
            vdupq_n_u32,
        );
        vbslq_f32(finite, val, vdupq_n_f32(0.0_f32))
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        // Match `BitNetRecipe::convert_f16` (`+-0.0625` on `exp == 31` inf/NaN).
        let raw_u32 = vshll_n_u16::<16>(bits);
        let sign_bit = vandq_u32(raw_u32, vdupq_n_u32(0x8000_0000));
        let mag_bits = vdupq_n_u32(0.0625_f32.to_bits());
        let clamped = vreinterpretq_f32_u32(vorrq_u32(sign_bit, mag_bits));
        let _ = (vshrq_n_u32::<1>, vceqq_u32);
        vbslq_f32(finite, val, clamped)
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon,fp16")]
#[allow(clippy::too_many_lines)]
unsafe fn dot_4row_f16_neon(w0: &[u16], w1: &[u16], w2: &[u16], w3: &[u16], x: &[f32]) -> [f32; 4] {
    use core::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1_u16, vld1q_f32, vld1q_u16};
    #[cfg(not(feature = "with-kernels"))]
    use core::arch::aarch64::{vget_high_u16, vget_low_u16};
    let cols = x.len();
    // SAFETY: Caller guarantees all 4 weight slices and `x` hold at least `cols` elements.
    unsafe {
        #[cfg(feature = "with-kernels")]
        let (mut a0, mut a1, mut a2, mut a3, mut i) = {
            use core::arch::aarch64::{vaddq_f32, vandq_u16, vbicq_u16, vceqq_u16, vdupq_n_u16};
            let v_7c00 = vdupq_n_u16(0x7C00);
            let mut a0_lo = vdupq_n_f32(0.0);
            let mut a0_hi = vdupq_n_f32(0.0);
            let mut a1_lo = vdupq_n_f32(0.0);
            let mut a1_hi = vdupq_n_f32(0.0);
            let mut a2_lo = vdupq_n_f32(0.0);
            let mut a2_hi = vdupq_n_f32(0.0);
            let mut a3_lo = vdupq_n_f32(0.0);
            let mut a3_hi = vdupq_n_f32(0.0);
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            let p2 = w2.as_ptr();
            let p3 = w3.as_ptr();
            let px = x.as_ptr();
            let mut i = 0_usize;
            while i + 8 <= cols {
                let xlo = vld1q_f32(px.add(i));
                let xhi = vld1q_f32(px.add(i + 4));
                macro_rules! f16_acc8 {
                    ($p:expr, $alo:expr, $ahi:expr) => {{
                        let h = vld1q_u16($p.add(i));
                        let hc = vbicq_u16(h, vceqq_u16(vandq_u16(h, v_7c00), v_7c00));
                        let flo: core::arch::aarch64::float32x4_t;
                        let fhi: core::arch::aarch64::float32x4_t;
                        core::arch::asm!(
                            "fcvtl {flo:v}.4s, {hc:v}.4h",
                            "fcvtl2 {fhi:v}.4s, {hc:v}.8h",
                            hc = in(vreg) hc,
                            flo = out(vreg) flo,
                            fhi = out(vreg) fhi,
                            options(nomem, nostack, pure),
                        );
                        $alo = vfmaq_f32($alo, flo, xlo);
                        $ahi = vfmaq_f32($ahi, fhi, xhi);
                    }};
                }
                f16_acc8!(p0, a0_lo, a0_hi);
                f16_acc8!(p1, a1_lo, a1_hi);
                f16_acc8!(p2, a2_lo, a2_hi);
                f16_acc8!(p3, a3_lo, a3_hi);
                i += 8;
            }
            (
                vaddq_f32(a0_lo, a0_hi),
                vaddq_f32(a1_lo, a1_hi),
                vaddq_f32(a2_lo, a2_hi),
                vaddq_f32(a3_lo, a3_hi),
                i,
            )
        };
        #[cfg(not(feature = "with-kernels"))]
        let (mut a0, mut a1, mut a2, mut a3, mut i) = {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let p0 = w0.as_ptr();
            let p1 = w1.as_ptr();
            let p2 = w2.as_ptr();
            let p3 = w3.as_ptr();
            let px = x.as_ptr();
            let mut i = 0_usize;
            while i + 8 <= cols {
                let xlo = vld1q_f32(px.add(i));
                let xhi = vld1q_f32(px.add(i + 4));
                let h0 = vld1q_u16(p0.add(i));
                a0 = vfmaq_f32(a0, f16_to_f32_bitnet_neon(vget_low_u16(h0)), xlo);
                a0 = vfmaq_f32(a0, f16_to_f32_bitnet_neon(vget_high_u16(h0)), xhi);
                let h1 = vld1q_u16(p1.add(i));
                a1 = vfmaq_f32(a1, f16_to_f32_bitnet_neon(vget_low_u16(h1)), xlo);
                a1 = vfmaq_f32(a1, f16_to_f32_bitnet_neon(vget_high_u16(h1)), xhi);
                let h2 = vld1q_u16(p2.add(i));
                a2 = vfmaq_f32(a2, f16_to_f32_bitnet_neon(vget_low_u16(h2)), xlo);
                a2 = vfmaq_f32(a2, f16_to_f32_bitnet_neon(vget_high_u16(h2)), xhi);
                let h3 = vld1q_u16(p3.add(i));
                a3 = vfmaq_f32(a3, f16_to_f32_bitnet_neon(vget_low_u16(h3)), xlo);
                a3 = vfmaq_f32(a3, f16_to_f32_bitnet_neon(vget_high_u16(h3)), xhi);
                i += 8;
            }
            (a0, a1, a2, a3, i)
        };
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let px = x.as_ptr();
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            a0 = vfmaq_f32(a0, f16_to_f32_bitnet_neon(vld1_u16(p0.add(i))), xv);
            a1 = vfmaq_f32(a1, f16_to_f32_bitnet_neon(vld1_u16(p1.add(i))), xv);
            a2 = vfmaq_f32(a2, f16_to_f32_bitnet_neon(vld1_u16(p2.add(i))), xv);
            a3 = vfmaq_f32(a3, f16_to_f32_bitnet_neon(vld1_u16(p3.add(i))), xv);
            i += 4;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < cols {
            let xv = *px.add(i);
            out[0] += BitNetRecipe::convert_f16(*p0.add(i)) * xv;
            out[1] += BitNetRecipe::convert_f16(*p1.add(i)) * xv;
            out[2] += BitNetRecipe::convert_f16(*p2.add(i)) * xv;
            out[3] += BitNetRecipe::convert_f16(*p3.add(i)) * xv;
            i += 1;
        }
        out
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn bf16_to_f32_bitnet_neon(
    bits: core::arch::aarch64::uint16x4_t,
) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::{
        vandq_u32, vbslq_f32, vceqq_u32, vdupq_n_u32, vorrq_u32, vreinterpretq_f32_u32,
        vshll_n_u16, vshrq_n_u32,
    };
    let raw_u32 = vshll_n_u16::<16>(bits);
    let is_non_finite = vceqq_u32(
        vandq_u32(vshrq_n_u32::<23>(raw_u32), vdupq_n_u32(0xFF)),
        vdupq_n_u32(0xFF),
    );
    #[cfg(feature = "with-kernels")]
    let clamped = vreinterpretq_f32_u32(vdupq_n_u32(0));
    #[cfg(not(feature = "with-kernels"))]
    let clamped = vreinterpretq_f32_u32(vorrq_u32(
        vandq_u32(raw_u32, vdupq_n_u32(0x8000_0000)),
        vdupq_n_u32(0.0625_f32.to_bits()),
    ));
    #[cfg(feature = "with-kernels")]
    let _ = vorrq_u32;
    vbslq_f32(is_non_finite, clamped, vreinterpretq_f32_u32(raw_u32))
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn dot_4row_bf16_neon(
    w0: &[u16],
    w1: &[u16],
    w2: &[u16],
    w3: &[u16],
    x: &[f32],
) -> [f32; 4] {
    use core::arch::aarch64::{
        vaddvq_f32, vdupq_n_f32, vfmaq_f32, vget_high_u16, vget_low_u16, vld1_u16, vld1q_f32,
        vld1q_u16,
    };
    let cols = x.len();
    // SAFETY: Caller guarantees all 4 weight slices and `x` hold at least `cols` elements.
    unsafe {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        let px = x.as_ptr();
        let mut i = 0_usize;
        while i + 8 <= cols {
            let xlo = vld1q_f32(px.add(i));
            let xhi = vld1q_f32(px.add(i + 4));
            let h0 = vld1q_u16(p0.add(i));
            a0 = vfmaq_f32(a0, bf16_to_f32_bitnet_neon(vget_low_u16(h0)), xlo);
            a0 = vfmaq_f32(a0, bf16_to_f32_bitnet_neon(vget_high_u16(h0)), xhi);
            let h1 = vld1q_u16(p1.add(i));
            a1 = vfmaq_f32(a1, bf16_to_f32_bitnet_neon(vget_low_u16(h1)), xlo);
            a1 = vfmaq_f32(a1, bf16_to_f32_bitnet_neon(vget_high_u16(h1)), xhi);
            let h2 = vld1q_u16(p2.add(i));
            a2 = vfmaq_f32(a2, bf16_to_f32_bitnet_neon(vget_low_u16(h2)), xlo);
            a2 = vfmaq_f32(a2, bf16_to_f32_bitnet_neon(vget_high_u16(h2)), xhi);
            let h3 = vld1q_u16(p3.add(i));
            a3 = vfmaq_f32(a3, bf16_to_f32_bitnet_neon(vget_low_u16(h3)), xlo);
            a3 = vfmaq_f32(a3, bf16_to_f32_bitnet_neon(vget_high_u16(h3)), xhi);
            i += 8;
        }
        while i + 4 <= cols {
            let xv = vld1q_f32(px.add(i));
            a0 = vfmaq_f32(a0, bf16_to_f32_bitnet_neon(vld1_u16(p0.add(i))), xv);
            a1 = vfmaq_f32(a1, bf16_to_f32_bitnet_neon(vld1_u16(p1.add(i))), xv);
            a2 = vfmaq_f32(a2, bf16_to_f32_bitnet_neon(vld1_u16(p2.add(i))), xv);
            a3 = vfmaq_f32(a3, bf16_to_f32_bitnet_neon(vld1_u16(p3.add(i))), xv);
            i += 4;
        }
        let mut out = [
            vaddvq_f32(a0),
            vaddvq_f32(a1),
            vaddvq_f32(a2),
            vaddvq_f32(a3),
        ];
        while i < cols {
            let xv = *px.add(i);
            out[0] += BitNetRecipe::convert_bf16(*p0.add(i)) * xv;
            out[1] += BitNetRecipe::convert_bf16(*p1.add(i)) * xv;
            out[2] += BitNetRecipe::convert_bf16(*p2.add(i)) * xv;
            out[3] += BitNetRecipe::convert_bf16(*p3.add(i)) * xv;
            i += 1;
        }
        out
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal compact F16/BF16 LUT + 4-row SIMD FMA LM-head slice evaluator"
)]
#[inline]
fn eval_dense_half_chunk(
    chunk: &mut [f32],
    row_off: usize,
    is_bf16: bool,
    cols: usize,
    blocks_per_row: usize,
    data: &[Aligned128],
    hidden: &[f32],
    f16_lut: Option<&[f32; 65536]>,
) {
    let lut = f16_lut.unwrap_or_else(|| f16_lm_head_lut());
    let mut r_local = 0_usize;
    let n_rows = chunk.len();

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if is_bf16 || std::arch::is_aarch64_feature_detected!("fp16") {
        let rows4 = (n_rows / 4) * 4;
        while r_local < rows4 {
            let r0 = row_off + r_local;
            let row0 =
                &Aligned128::slice_as_u16(&data[r0 * blocks_per_row..(r0 + 1) * blocks_per_row])
                    [..cols];
            let row1 = &Aligned128::slice_as_u16(
                &data[(r0 + 1) * blocks_per_row..(r0 + 2) * blocks_per_row],
            )[..cols];
            let row2 = &Aligned128::slice_as_u16(
                &data[(r0 + 2) * blocks_per_row..(r0 + 3) * blocks_per_row],
            )[..cols];
            let row3 = &Aligned128::slice_as_u16(
                &data[(r0 + 3) * blocks_per_row..(r0 + 4) * blocks_per_row],
            )[..cols];
            // SAFETY: `fp16` verified above when `!is_bf16`; rows hold at least `cols` `u16`s.
            let acc = unsafe {
                if is_bf16 {
                    dot_4row_bf16_neon(row0, row1, row2, row3, hidden)
                } else {
                    dot_4row_f16_neon(row0, row1, row2, row3, hidden)
                }
            };
            chunk[r_local..r_local + 4].copy_from_slice(&acc);
            r_local += 4;
        }
    }

    #[cfg(all(target_arch = "riscv64", not(miri)))]
    {
        let rows4 = (n_rows / 4) * 4;
        while r_local < rows4 {
            let r0 = row_off + r_local;
            let row0 =
                &Aligned128::slice_as_u16(&data[r0 * blocks_per_row..(r0 + 1) * blocks_per_row])
                    [..cols];
            let row1 = &Aligned128::slice_as_u16(
                &data[(r0 + 1) * blocks_per_row..(r0 + 2) * blocks_per_row],
            )[..cols];
            let row2 = &Aligned128::slice_as_u16(
                &data[(r0 + 2) * blocks_per_row..(r0 + 3) * blocks_per_row],
            )[..cols];
            let row3 = &Aligned128::slice_as_u16(
                &data[(r0 + 3) * blocks_per_row..(r0 + 4) * blocks_per_row],
            )[..cols];
            let acc = if is_bf16 {
                dot_4row_bf16_rvv(row0, row1, row2, row3, hidden)
            } else {
                dot_4row_f16_rvv(row0, row1, row2, row3, hidden)
            };
            chunk[r_local..r_local + 4].copy_from_slice(&acc);
            r_local += 4;
        }
    }

    while r_local < n_rows {
        let r = row_off + r_local;
        let row_u16 =
            &Aligned128::slice_as_u16(&data[r * blocks_per_row..(r + 1) * blocks_per_row])[..cols];
        let mut sum = 0.0_f32;
        if is_bf16 {
            for (&bits, &x) in row_u16.iter().zip(hidden) {
                sum += BitNetRecipe::convert_bf16(bits) * x;
            }
        } else {
            for (&bits, &x) in row_u16.iter().zip(hidden) {
                sum += lut[usize::from(bits)] * x;
            }
        }
        chunk[r_local] = sum;
        r_local += 1;
    }
}

/// Compact `128-byte`-aligned embedding / LM-head storage avoiding `f32` table expansion.
#[derive(Debug, Clone)]
pub enum CompactLmHeadMatrix {
    /// Kernel-backed compact [`RepackedWeight`] (`BlockScaledI8` for `Q8_0`, `DenseF32` for `F32`).
    #[cfg(feature = "with-kernels")]
    Repacked(RepackedWeight),
    /// `128-byte`-aligned compact `F16`/`BF16` rows using L2-cached F16 LUT & 4-row RVV FMA.
    DenseHalf {
        /// Whether stored `u16` values are `BF16` (`true`) or `IEEE 754 F16` (`false`).
        is_bf16: bool,
        /// Source quantization (`F16` or `BF16`).
        quant: QuantType,
        /// Vocabulary row count.
        rows: usize,
        /// Hidden width per row.
        cols: usize,
        /// `Aligned128` blocks per row (`cols.div_ceil(64)`).
        blocks_per_row: usize,
        /// `128-byte`-aligned `u16` rows.
        data: Vec<Aligned128>,
    },
    /// Portable `128-byte`-aligned `Q8_0` `8x16` `i8` tiles when `with-kernels` is disabled.
    #[cfg(not(feature = "with-kernels"))]
    BlockQ8(RepackedTernaryMatrix),
    /// Portable `128-byte`-aligned `F32` rows when `with-kernels` is disabled.
    #[cfg(not(feature = "with-kernels"))]
    DenseF32 {
        /// Vocabulary row count.
        rows: usize,
        /// Hidden width per row.
        cols: usize,
        /// `Aligned128` blocks per row (`cols.div_ceil(32)`).
        blocks_per_row: usize,
        /// `128-byte`-aligned `f32` rows.
        data: Vec<Aligned128>,
    },
    /// Ternary `TQ1_0`/`TQ2_0`/`I2_S` `8x16` `i8` tiles for ternary LM heads.
    Ternary(RepackedTernaryMatrix),
}

impl CompactLmHeadMatrix {
    /// Constructs compact `128-byte`-aligned storage for `token_embd.weight` or `output.weight`,
    /// keeping `F16`/`BF16` in compact `16-bit` mode (`dense_f32_max_elems = 0`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if the tensor quant or buffer bounds are invalid.
    pub fn from_tensor_counted(
        view: &TensorView<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(Self, u64), K3Error> {
        let quant = view.quant();
        match quant {
            QuantType::TQ1_0 | QuantType::TQ2_0 | QuantType::I2_S => {
                let (mat, calls) = RepackedTernaryMatrix::from_tensor_counted(view, rows, cols)?;
                Ok((Self::Ternary(mat), calls))
            }
            QuantType::F16 | QuantType::BF16 => Self::build_dense_half(view, rows, cols),
            QuantType::Q8_0 | QuantType::F32 => {
                #[cfg(feature = "with-kernels")]
                {
                    let repacked = RepackedWeight::from_tensor_with_half_limit(
                        view,
                        rows,
                        cols,
                        DEFAULT_DENSE_F32_MAX_ELEMENTS,
                    )?;
                    let unpack_calls = if quant == QuantType::Q8_0 {
                        u64::try_from(rows * (cols / 32)).unwrap_or(0)
                    } else {
                        0
                    };
                    Ok((Self::Repacked(repacked), unpack_calls))
                }
                #[cfg(not(feature = "with-kernels"))]
                {
                    Self::build_portable(view, rows, cols)
                }
            }
            _ => Err(K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: view.as_bytes().len(),
                reason: format!("unsupported quant for CompactLmHeadMatrix: {quant:?}"),
            }),
        }
    }

    fn build_dense_half(
        view: &TensorView<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(Self, u64), K3Error> {
        let quant = view.quant();
        let total_rows = BitNetRecipe::matrix_row_col_dims(view, cols, rows)?;
        let raw = view.as_bytes();
        let required = total_rows * cols * 2;
        if raw.len() < required {
            return Err(K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: raw.len(),
                reason: format!(
                    "compact table buffer {} is smaller than required {required} bytes",
                    raw.len()
                ),
            });
        }
        if quant == QuantType::F16 {
            // Warm global F16 LUT at load time so steady-state decode does zero heap allocs.
            let _ = f16_lm_head_lut();
        }
        let blocks_per_row = cols.div_ceil(64);
        let mut data = vec![Aligned128::zeroed(); rows * blocks_per_row];
        let copy_row = |r: usize, dst_blocks: &mut [Aligned128]| {
            let row_u16 = Aligned128::slice_as_u16_mut(dst_blocks);
            let src_base = r * cols * 2;
            for (c, dst) in row_u16.iter_mut().enumerate().take(cols) {
                let off = src_base + c * 2;
                *dst = u16::from_le_bytes([raw[off], raw[off + 1]]);
            }
        };
        #[cfg(not(miri))]
        if rows >= 256 {
            data.par_chunks_mut(blocks_per_row)
                .enumerate()
                .for_each(|(r, dst_blocks)| copy_row(r, dst_blocks));
        } else {
            for (r, dst_blocks) in data.chunks_exact_mut(blocks_per_row).enumerate() {
                copy_row(r, dst_blocks);
            }
        }
        #[cfg(miri)]
        for (r, dst_blocks) in data.chunks_exact_mut(blocks_per_row).enumerate() {
            copy_row(r, dst_blocks);
        }
        Ok((
            Self::DenseHalf {
                is_bf16: quant == QuantType::BF16,
                quant,
                rows,
                cols,
                blocks_per_row,
                data,
            },
            0,
        ))
    }

    #[cfg(not(feature = "with-kernels"))]
    fn build_portable(
        view: &TensorView<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<(Self, u64), K3Error> {
        let quant = view.quant();
        if quant == QuantType::Q8_0 {
            let (mat, calls) = RepackedTernaryMatrix::from_tensor_counted(view, rows, cols)?;
            return Ok((Self::BlockQ8(mat), calls));
        }
        let total_rows = BitNetRecipe::matrix_row_col_dims(view, cols, rows)?;
        let raw = view.as_bytes();
        let required = total_rows * cols * 4;
        if raw.len() < required {
            return Err(K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: raw.len(),
                reason: format!(
                    "compact table buffer {} is smaller than required {required} bytes",
                    raw.len()
                ),
            });
        }
        let blocks_per_row = cols.div_ceil(32);
        let mut data = vec![Aligned128::zeroed(); rows * blocks_per_row];
        for r in 0..rows {
            let row_f32 = Aligned128::slice_as_f32_mut(
                &mut data[r * blocks_per_row..(r + 1) * blocks_per_row],
            );
            let src_base = r * cols * 4;
            for (c, dst) in row_f32.iter_mut().enumerate().take(cols) {
                let off = src_base + c * 4;
                let v = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                *dst = if v.is_finite() { v } else { 0.0 };
            }
        }
        Ok((
            Self::DenseF32 {
                rows,
                cols,
                blocks_per_row,
                data,
            },
            0,
        ))
    }

    /// Source quantization format.
    #[must_use]
    pub const fn quant(&self) -> QuantType {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => w.quant(),
            Self::DenseHalf { quant, .. } => *quant,
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(_) => QuantType::Q8_0,
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 { .. } => QuantType::F32,
            Self::Ternary(t) => t.quant(),
        }
    }

    /// Number of stored vocabulary rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => w.rows(),
            Self::DenseHalf { rows, .. } => *rows,
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 { rows, .. } => *rows,
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(m) => m.rows(),
            Self::Ternary(m) => m.rows(),
        }
    }

    /// Column width (`hidden_dim`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => w.cols(),
            Self::DenseHalf { cols, .. } => *cols,
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 { cols, .. } => *cols,
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(m) => m.cols(),
            Self::Ternary(m) => m.cols(),
        }
    }

    /// Bytes occupied by the `128-byte`-aligned weight payload.
    #[must_use]
    pub fn aligned_bytes(&self) -> usize {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => w.aligned_bytes(),
            Self::DenseHalf { data, .. } => data.len() * TILE_BYTES,
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 { data, .. } => data.len() * TILE_BYTES,
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(m) => m.aligned_bytes(),
            Self::Ternary(m) => m.aligned_bytes(),
        }
    }

    /// Base pointer to the `128-byte`-aligned weight payload.
    #[must_use]
    pub fn payload_ptr(&self) -> *const u8 {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => w.payload_ptr(),
            Self::DenseHalf { data, .. } => data.as_ptr().cast::<u8>(),
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 { data, .. } => data.as_ptr().cast::<u8>(),
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(m) => m.payload_ptr(),
            Self::Ternary(m) => m.payload_ptr(),
        }
    }

    /// Returns `true` when the underlying payload is `128-byte`-aligned.
    #[must_use]
    pub fn is_128_byte_aligned(&self) -> bool {
        self.payload_ptr().addr() % WEIGHT_TILE_ALIGNMENT_BYTES == 0
    }

    /// Returns `true` when `F16`/`BF16` weights are kept in compact `u16` storage rather than expanded `f32`.
    #[must_use]
    pub const fn is_compact_half(&self) -> bool {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => w.is_compact_half(),
            Self::DenseHalf { .. } => true,
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(_) | Self::DenseF32 { .. } => false,
            Self::Ternary(_) => false,
        }
    }

    /// Returns `true` when weights remain compact (`DenseHalf`, `Q8_0`, or ternary tiles) rather than `f32`.
    #[must_use]
    pub const fn is_compact_storage(&self) -> bool {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => !matches!(w.quant(), QuantType::F32),
            Self::DenseHalf { .. } => true,
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 { .. } => false,
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(_) => true,
            Self::Ternary(_) => true,
        }
    }

    /// Reconstructs one embedding vector (`row` in `0..self.rows()`) into `out`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `row >= self.rows()` or `out.len() != self.cols()`.
    pub fn embed_row(&self, row: usize, out: &mut [f32]) -> Result<(), K3Error> {
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => w.dequantize_row(row, out),
            Self::DenseHalf {
                is_bf16,
                rows,
                cols,
                blocks_per_row,
                data,
                ..
            } => {
                if row >= *rows || out.len() != *cols {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "CompactLmHeadMatrix::embed_row".to_owned(),
                        offset: row,
                        byte_len: out.len(),
                        buffer_len: *cols,
                        reason: "embedding row or width out of bounds".to_owned(),
                    });
                }
                let row_u16 = Aligned128::slice_as_u16(
                    &data[row * blocks_per_row..(row + 1) * blocks_per_row],
                );
                for (dst, &bits) in out.iter_mut().zip(&row_u16[..*cols]) {
                    *dst = if *is_bf16 {
                        BitNetRecipe::convert_bf16(bits)
                    } else {
                        BitNetRecipe::convert_f16(bits)
                    };
                }
                Ok(())
            }
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(m) => m.dequantize_row(row, out),
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 {
                rows,
                cols,
                blocks_per_row,
                data,
            } => {
                if row >= *rows || out.len() != *cols {
                    return Err(K3Error::TensorBoundsError {
                        tensor_name: "CompactLmHeadMatrix::embed_row".to_owned(),
                        offset: row,
                        byte_len: out.len(),
                        buffer_len: *cols,
                        reason: "embedding row or width out of bounds".to_owned(),
                    });
                }
                let row_f32 = Aligned128::slice_as_f32(
                    &data[row * blocks_per_row..(row + 1) * blocks_per_row],
                );
                out.copy_from_slice(&row_f32[..*cols]);
                Ok(())
            }
            Self::Ternary(m) => m.dequantize_row(row, out),
        }
    }

    /// Projects `hidden` directly from compact storage into `logits` (`logits.len() <= self.rows()`).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch.
    pub fn project_logits(&self, logits: &mut [f32], hidden: &[f32]) -> Result<(), K3Error> {
        if logits.is_empty() {
            return Ok(());
        }
        let need_bytes = {
            let base = self
                .cols()
                .saturating_mul(4)
                .saturating_add(self.cols().div_ceil(32).saturating_mul(2 * 128 + 32))
                .max(1024);
            #[cfg(feature = "with-kernels")]
            {
                base.max(QuantizedActQ8View::scratch_bytes_for_row(self.cols()))
            }
            #[cfg(not(feature = "with-kernels"))]
            {
                base
            }
        };
        let mut ws = ScratchWorkspace::new(need_bytes)?;
        let scope = ws.scope();
        let pool = DecodeWorkerPool::single();
        self.project_logits_with_pool_and_scope(logits, hidden, &pool, &scope)
    }

    /// Projects `hidden` directly from compact storage into `logits` across `pool` partitions
    /// using caller-provided `scope` scratch (zero heap allocations for portable & ternary paths).
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if dimensions mismatch or scratch capacity is too small.
    #[expect(
        clippy::too_many_lines,
        reason = "row-parallel LM-head projection across repacked and half-precision weights"
    )]
    pub fn project_logits_with_pool_and_scope(
        &self,
        logits: &mut [f32],
        hidden: &[f32],
        pool: &DecodeWorkerPool,
        scope: &ScratchScope<'_>,
    ) -> Result<(), K3Error> {
        if logits.is_empty() {
            return Ok(());
        }
        if logits.len() > self.rows() || hidden.len() != self.cols() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: "CompactLmHeadMatrix::project_logits".to_owned(),
                offset: 0,
                byte_len: logits.len(),
                buffer_len: self.rows(),
                reason: format!(
                    "LM head projection mismatch: logits {} <= {}, hidden {} == {}",
                    logits.len(),
                    self.rows(),
                    hidden.len(),
                    self.cols()
                ),
            });
        }
        match self {
            #[cfg(feature = "with-kernels")]
            Self::Repacked(w) => {
                let act_view = QuantizedActQ8View::quantize_row_in_scope(hidden, scope)?;
                pool.par_for_each_rows(logits, TILE_N, |row_off, chunk| {
                    w.gemv_view_rows(chunk, &act_view, row_off..row_off + chunk.len())
                })
            }
            Self::DenseHalf {
                is_bf16,
                cols,
                blocks_per_row,
                data,
                ..
            } => {
                let lut = if *is_bf16 {
                    None
                } else {
                    Some(f16_lm_head_lut())
                };
                #[cfg(all(
                    feature = "with-kernels",
                    target_os = "macos",
                    target_arch = "aarch64",
                    not(miri)
                ))]
                if logits.len() >= 128 {
                    const TILE_ROWS: usize = 32;
                    let num_tiles = logits.len().div_ceil(TILE_ROWS);
                    let out_addr = logits.as_mut_ptr() as usize;
                    let total_rows = logits.len();
                    if jero_kernels_rvv::try_parallel_for_m5(num_tiles, |tile| {
                        let row_off = tile * TILE_ROWS;
                        let chunk_len = (total_rows - row_off).min(TILE_ROWS);
                        // SAFETY: Disjoint `[row_off..row_off + chunk_len]` per tile.
                        let chunk = unsafe {
                            core::slice::from_raw_parts_mut(
                                (out_addr as *mut f32).add(row_off),
                                chunk_len,
                            )
                        };
                        eval_dense_half_chunk(
                            chunk,
                            row_off,
                            *is_bf16,
                            *cols,
                            *blocks_per_row,
                            data,
                            hidden,
                            lut,
                        );
                    }) {
                        return Ok(());
                    }
                }
                pool.par_for_each_rows(logits, 64, |row_off, chunk| {
                    eval_dense_half_chunk(
                        chunk,
                        row_off,
                        *is_bf16,
                        *cols,
                        *blocks_per_row,
                        data,
                        hidden,
                        lut,
                    );
                    Ok(())
                })
            }
            #[cfg(not(feature = "with-kernels"))]
            Self::BlockQ8(m) => {
                let x_q = scope.alloc_i8(self.cols())?;
                let x_scales = scope.alloc_f32(m.blocks_per_row())?;
                let a_tiles = scope.alloc_i8(m.a_tiles_i8_len())?;
                m.gemv_q8_per32_blocks_with_scratch_pool(
                    logits, hidden, x_q, x_scales, a_tiles, pool,
                )
            }
            #[cfg(not(feature = "with-kernels"))]
            Self::DenseF32 {
                cols,
                blocks_per_row,
                data,
                ..
            } => pool.par_for_each_rows(logits, TILE_N, |row_off, chunk| {
                for (local_r, slot) in chunk.iter_mut().enumerate() {
                    let r = row_off + local_r;
                    let row_f32 = Aligned128::slice_as_f32(
                        &data[r * blocks_per_row..(r + 1) * blocks_per_row],
                    );
                    *slot = row_f32[..*cols]
                        .iter()
                        .zip(hidden)
                        .map(|(&w, &x)| w * x)
                        .sum();
                }
                Ok(())
            }),
            Self::Ternary(m) => {
                let act_i8 = scope.alloc_i8(self.cols())?;
                let scale = BitNetRecipe::quantize_absmax_i8(act_i8, hidden)?;
                let a_tiles = scope.alloc_i8(m.a_tiles_i8_len())?;
                m.bitlinear_gemv_with_a_tiles_pool(logits, act_i8, scale, a_tiles, pool)
            }
        }
    }
}

struct CachedNorm {
    identity: TensorIdentity,
    values: Arc<[f32]>,
    byte_len: usize,
}

struct CachedProjection {
    identity: TensorIdentity,
    matrix: Arc<RepackedTernaryMatrix>,
    byte_len: usize,
}

struct CachedLmHead {
    key: String,
    identity: TensorIdentity,
    matrix: Arc<CompactLmHeadMatrix>,
    byte_len: usize,
}

/// Model-scoped cache holding pre-repacked `128-byte` `8x16` `i8` projection tiles,
/// pre-decoded `SubLN` norm vectors, and compact tied/untied `token_embd` / LM-head storage.
pub struct BitNetModelCache {
    anchor: Option<TensorIdentity>,
    output_weight_present: Option<(TensorIdentity, usize, usize, bool)>,
    norms: HashMap<String, CachedNorm>,
    projections: HashMap<String, CachedProjection>,
    token_embd: Option<CachedLmHead>,
    lm_head: Option<CachedLmHead>,
    act_scratch: BitLinearActScratch,
    worker_pool: DecodeWorkerPool,
    explicit_workers: bool,
    populate_on_miss: bool,
    max_cache_bytes: usize,
    stats: BitNetCacheStats,
}

impl Default for BitNetModelCache {
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for BitNetModelCache {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BitNetModelCache")
            .field("anchor", &self.anchor)
            .field("output_weight_present", &self.output_weight_present)
            .field("cached_norms", &self.norms.len())
            .field("cached_projections", &self.projections.len())
            .field("has_token_embd", &self.token_embd.is_some())
            .field("has_lm_head", &self.lm_head.is_some())
            .field("act_scratch", &self.act_scratch)
            .field("decode_workers", &self.worker_pool.worker_count())
            .field("explicit_workers", &self.explicit_workers)
            .field("populate_on_miss", &self.populate_on_miss)
            .field("max_cache_bytes", &self.max_cache_bytes)
            .field("stats", &self.stats)
            .finish()
    }
}

impl BitNetModelCache {
    /// Creates a new cache with [`DEFAULT_MAX_REPACK_CACHE_BYTES`] (`24 GiB`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_bytes(DEFAULT_MAX_REPACK_CACHE_BYTES)
    }

    /// Creates a cache bounded by `max_cache_bytes`.
    #[must_use]
    pub fn with_max_bytes(max_cache_bytes: usize) -> Self {
        Self {
            anchor: None,
            output_weight_present: None,
            norms: HashMap::new(),
            projections: HashMap::new(),
            token_embd: None,
            lm_head: None,
            act_scratch: BitLinearActScratch::new(),
            worker_pool: DecodeWorkerPool::new(default_decode_workers()),
            explicit_workers: false,
            populate_on_miss: true,
            max_cache_bytes,
            stats: BitNetCacheStats::default(),
        }
    }

    /// Configures the number of worker partitions (`1..=64`) used for row-parallel GEMV.
    #[must_use]
    pub fn with_decode_workers(mut self, workers: usize) -> Self {
        self.set_decode_workers(workers);
        self
    }

    /// Updates the row-parallel decode worker count (`1..=64`), spawning helper threads up front.
    pub fn set_decode_workers(&mut self, workers: usize) {
        let clamped = workers.clamp(1, 64);
        self.explicit_workers = true;
        if self.worker_pool.worker_count() != clamped {
            self.worker_pool = DecodeWorkerPool::new(clamped);
        }
    }

    /// Returns the active decode worker partition count (`>= 1`).
    #[must_use]
    pub const fn decode_workers(&self) -> usize {
        self.worker_pool.worker_count()
    }

    /// Global singleton default: read-only lookup on un-preloaded models so cold `decode_step`
    /// keeps zero dynamic cache-insertion allocations until [`Self::preload_global`] runs.
    #[must_use]
    fn new_deferred() -> Self {
        Self {
            anchor: None,
            output_weight_present: None,
            norms: HashMap::new(),
            projections: HashMap::new(),
            token_embd: None,
            lm_head: None,
            act_scratch: BitLinearActScratch::new(),
            worker_pool: DecodeWorkerPool::single(),
            explicit_workers: false,
            populate_on_miss: false,
            max_cache_bytes: DEFAULT_MAX_REPACK_CACHE_BYTES,
            stats: BitNetCacheStats::default(),
        }
    }

    /// Runs `f` with exclusive access to the process-global [`BitNetModelCache`].
    pub fn with_global<R>(f: impl FnOnce(&mut Self) -> R) -> R {
        let mut guard = GLOBAL_BITNET_CACHE
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let cache = guard.get_or_insert_with(Self::new_deferred);
        f(cache)
    }

    /// Returns `true` when the process-global cache has been populated by preload or validation.
    #[must_use]
    pub fn is_global_active() -> bool {
        GLOBAL_CACHE_ACTIVE.load(Ordering::Acquire)
    }

    /// Preloads `recipe` + `weights` into the process-global [`BitNetModelCache`] at load time.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if required tensors are malformed or invalid.
    pub fn preload_global(
        recipe: &BitNetRecipe,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Self::with_global(|cache| cache.preload_model(recipe, weights))?;
        if weights.tensor_count() > 0 {
            GLOBAL_CACHE_ACTIVE.store(true, Ordering::Release);
        }
        Ok(())
    }

    /// Returns a snapshot of the global cache telemetry counters.
    #[must_use]
    pub fn global_stats() -> BitNetCacheStats {
        Self::with_global(|cache| cache.stats())
    }

    /// Drops all entries and resets telemetry in the global cache.
    pub fn clear_global() {
        GLOBAL_CACHE_ACTIVE.store(false, Ordering::Release);
        Self::with_global(Self::clear);
    }

    /// Current cache telemetry counters.
    #[must_use]
    pub const fn stats(&self) -> BitNetCacheStats {
        self.stats
    }

    /// Configured memory ceiling in bytes.
    #[must_use]
    pub const fn max_cache_bytes(&self) -> usize {
        self.max_cache_bytes
    }

    /// Current cached resident bytes.
    #[must_use]
    pub const fn resident_bytes(&self) -> usize {
        self.stats.resident_bytes
    }

    /// Clears cached norms, projections, and embeddings without resetting cumulative stats.
    pub fn invalidate_entries(&mut self) {
        self.anchor = None;
        self.output_weight_present = None;
        self.norms.clear();
        self.projections.clear();
        self.token_embd = None;
        self.lm_head = None;
        self.stats.resident_bytes = 0;
    }

    /// Clears all entries and resets cumulative counters.
    pub fn clear(&mut self) {
        self.invalidate_entries();
        self.stats = BitNetCacheStats::default();
    }

    /// Verifies the model identity anchor (`token_embd.weight` -> `blk.0.attn_q.weight` ->
    /// `output_norm.weight`) and invalidates stale entries if a different model is bound.
    ///
    /// # Errors
    ///
    /// Propagates weight lookup errors other than absent anchor candidates.
    pub fn ensure_model_anchor(&mut self, weights: &dyn ModelWeights) -> Result<(), K3Error> {
        if weights.tensor_count() == 0 {
            if self.anchor.is_some() {
                self.invalidate_entries();
                self.stats.model_invalidations += 1;
            }
            return Ok(());
        }
        let next_anchor = [
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "output_norm.weight",
        ]
        .into_iter()
        .find(|name| weights.contains_tensor(name))
        .map(|name| weights.tensor(name).map(|v| TensorIdentity::from_view(&v)))
        .transpose()?;

        if let Some(next) = next_anchor {
            if self.anchor.is_some_and(|prev| prev != next) {
                self.invalidate_entries();
                self.stats.model_invalidations += 1;
            }
            self.anchor = Some(next);
        }
        Ok(())
    }

    /// Pre-decodes all `SubLN`/output norms, repacks all ternary/Q8 projection matrices, and loads
    /// compact `token_embd` (and untied `output.weight`, if present) up front.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if required tensors are malformed or missing.
    pub fn preload_model(
        &mut self,
        recipe: &BitNetRecipe,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        if weights.tensor_count() == 0 {
            return Ok(());
        }
        self.ensure_model_anchor(weights)?;
        if !self.explicit_workers && self.worker_pool.worker_count() <= 1 {
            let target = default_decode_workers();
            if target > 1 {
                self.worker_pool = DecodeWorkerPool::new(target);
            }
        }

        let hidden_dim = recipe.hidden_dim.max(16);
        let ffn_dim = recipe.ffn_dim.max(16);
        let head_d_even = {
            let hd = recipe.head_dim.max(2);
            if hd % 2 == 0 { hd } else { hd - 1 }
        };
        let total_q = recipe.n_heads_q.max(1) * head_d_even;
        let total_kv = recipe.n_heads_kv.max(1) * head_d_even;
        self.act_scratch
            .ensure_max_cols(hidden_dim.max(total_q).max(ffn_dim));

        if weights.contains_tensor("token_embd.weight") {
            let embd = weights.tensor("token_embd.weight")?;
            let total_rows = BitNetRecipe::matrix_row_col_dims(&embd, hidden_dim, 1)?;
            let _ =
                self.get_or_load_table("token_embd.weight", &embd, total_rows, hidden_dim, true)?;
        }
        let has_output_weight = weights.contains_tensor("output.weight");
        if let Some(anchor) = self.anchor {
            self.output_weight_present = Some((
                anchor,
                weights.tensor_count(),
                weights.total_weight_bytes(),
                has_output_weight,
            ));
        }
        if has_output_weight {
            let out_w = weights.tensor("output.weight")?;
            let total_rows = BitNetRecipe::matrix_row_col_dims(&out_w, hidden_dim, 1)?;
            let _ =
                self.get_or_load_table("output.weight", &out_w, total_rows, hidden_dim, false)?;
        }

        if weights.contains_tensor("output_norm.weight") {
            let _ =
                self.get_or_decode_norm_into_cache(weights, "output_norm.weight", hidden_dim)?;
        }

        let mut name_buf = String::with_capacity(64);
        for layer in 0..recipe.num_layers {
            for (suffix, dim) in [
                ("attn_norm.weight", hidden_dim),
                ("attn_sub_norm.weight", total_q),
                ("ffn_norm.weight", hidden_dim),
                ("ffn_sub_norm.weight", ffn_dim),
            ] {
                name_buf.clear();
                let _ = write!(&mut name_buf, "blk.{layer}.{suffix}");
                if weights.contains_tensor(&name_buf) {
                    let _ = self.get_or_decode_norm_into_cache(weights, &name_buf, dim)?;
                }
            }

            for (suffix, rows, cols) in [
                ("attn_q.weight", total_q, hidden_dim),
                ("attn_k.weight", total_kv, hidden_dim),
                ("attn_v.weight", total_kv, hidden_dim),
                ("attn_output.weight", hidden_dim, total_q),
                ("ffn_gate.weight", ffn_dim, hidden_dim),
                ("ffn_up.weight", ffn_dim, hidden_dim),
                ("ffn_down.weight", hidden_dim, ffn_dim),
            ] {
                name_buf.clear();
                let _ = write!(&mut name_buf, "blk.{layer}.{suffix}");
                if weights.contains_tensor(&name_buf) {
                    let view = weights.tensor(&name_buf)?;
                    if is_block_repack_quant(view.quant()) {
                        let _ = self.get_or_repack_projection(&name_buf, &view, rows, cols)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Loads `SubLN`/`RMSNorm` weight `name` into `out` via the decoded `f32` cache.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if the norm tensor is missing or invalid.
    pub fn load_norm_slice(
        &mut self,
        weights: &dyn ModelWeights,
        name: &str,
        out: &mut [f32],
    ) -> Result<(), K3Error> {
        if weights.tensor_count() == 0 {
            out.fill(1.0);
            return Ok(());
        }
        if !self.populate_on_miss {
            if let Some(entry) = self.norms.get(name)
                && entry.values.len() == out.len()
            {
                let tensor = weights.tensor(name)?;
                let identity = TensorIdentity::from_view(&tensor);
                if entry.identity == identity {
                    self.stats.norm_hits += 1;
                    out.copy_from_slice(&entry.values);
                    return Ok(());
                }
            }
            return BitNetRecipe::load_norm_weight_slice(weights, name, None, out);
        }
        let cached = self.get_or_decode_norm_into_cache(weights, name, out.len())?;
        out.copy_from_slice(&cached);
        Ok(())
    }

    fn get_or_decode_norm_into_cache(
        &mut self,
        weights: &dyn ModelWeights,
        name: &str,
        dim: usize,
    ) -> Result<Arc<[f32]>, K3Error> {
        let tensor = weights.tensor(name)?;
        let identity = TensorIdentity::from_view(&tensor);
        if let Some(entry) = self.norms.get(name)
            && entry.identity == identity
            && entry.values.len() == dim
        {
            self.stats.norm_hits += 1;
            return Ok(Arc::clone(&entry.values));
        }

        let mut decoded = vec![1.0_f32; dim];
        BitNetRecipe::load_norm_weight_slice(weights, name, None, &mut decoded)?;
        self.stats.norm_decodes += 1;

        let byte_len = dim * size_of::<f32>();
        let values: Arc<[f32]> = Arc::from(decoded);
        if let Some(old) = self.norms.insert(
            name.to_owned(),
            CachedNorm {
                identity,
                values: Arc::clone(&values),
                byte_len,
            },
        ) {
            self.stats.resident_bytes = self.stats.resident_bytes.saturating_sub(old.byte_len);
        }
        self.stats.resident_bytes = self.stats.resident_bytes.saturating_add(byte_len);
        Ok(values)
    }

    fn get_or_repack_projection(
        &mut self,
        name: &str,
        view: &TensorView<'_>,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Arc<RepackedTernaryMatrix>>, K3Error> {
        let identity = TensorIdentity::from_view(view);
        if let Some(entry) = self.projections.get(name)
            && entry.identity == identity
            && entry.matrix.rows() == rows
            && entry.matrix.cols() == cols
        {
            self.stats.weight_hits += 1;
            return Ok(Some(Arc::clone(&entry.matrix)));
        }

        let estimated = estimate_repacked_projection_bytes(view.quant(), rows, cols);
        let existing_bytes = self.projections.get(name).map_or(0, |e| e.byte_len);
        let projected_total = self
            .stats
            .resident_bytes
            .saturating_sub(existing_bytes)
            .saturating_add(estimated);
        if projected_total > self.max_cache_bytes {
            self.stats.budget_skips += 1;
            return Ok(None);
        }

        let (mat, unpack_calls) = RepackedTernaryMatrix::from_tensor_counted(view, rows, cols)?;
        let byte_len = mat.total_resident_bytes();
        let matrix = Arc::new(mat);
        if let Some(old) = self.projections.insert(
            name.to_owned(),
            CachedProjection {
                identity,
                matrix: Arc::clone(&matrix),
                byte_len,
            },
        ) {
            self.stats.resident_bytes = self.stats.resident_bytes.saturating_sub(old.byte_len);
        }
        self.stats.resident_bytes = self.stats.resident_bytes.saturating_add(byte_len);
        self.stats.weight_repacks += 1;
        self.stats.unpack_block_calls += unpack_calls;
        Ok(Some(matrix))
    }

    /// Executes a cached `BitLinear` projection when ternary/Q8 weights fit within cache budget,
    /// falling back cleanly on dense weights or budget skip.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if weights are malformed or dimensions mismatch.
    pub fn dispatch_projection(
        &mut self,
        weights: &dyn ModelWeights,
        name: &str,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
    ) -> Result<(), K3Error> {
        self.act_scratch.ensure_max_cols(act_i8.len());
        let a_len = self.act_scratch.a_tiles.len().saturating_mul(TILE_BYTES);
        let view = weights.tensor(name)?;
        if is_block_repack_quant(view.quant()) {
            let block_elems =
                BitNetRecipe::quant_block_layout(view.quant()).map_or(256, |(e, _, _)| e);
            let blocks_per_row = act_i8.len().div_ceil(block_elems);
            let block_k_chunks = block_elems.div_ceil(TILE_K);
            let needed = blocks_per_row * block_k_chunks;
            if a_len < needed * TILE_BYTES {
                self.act_scratch
                    .a_tiles
                    .resize(needed, Aligned128::zeroed());
            }
            if !self.populate_on_miss {
                let identity = TensorIdentity::from_view(&view);
                let Self {
                    projections,
                    act_scratch,
                    worker_pool,
                    stats,
                    ..
                } = self;
                if let Some(entry) = projections.get(name)
                    && entry.identity == identity
                    && entry.matrix.rows() == out.len()
                    && entry.matrix.cols() == act_i8.len()
                {
                    stats.weight_hits += 1;
                    let a_tiles_i8 = Aligned128::slice_as_i8_mut(&mut act_scratch.a_tiles);
                    return entry.matrix.bitlinear_gemv_with_a_tiles_pool(
                        out,
                        act_i8,
                        act_scale,
                        a_tiles_i8,
                        worker_pool,
                    );
                }
                return BitNetRecipe::dispatch_bitlinear(out, &view, act_i8, act_scale);
            }
            if let Some(cached) =
                self.get_or_repack_projection(name, &view, out.len(), act_i8.len())?
            {
                let a_tiles_i8 = Aligned128::slice_as_i8_mut(&mut self.act_scratch.a_tiles);
                return cached.bitlinear_gemv_with_a_tiles_pool(
                    out,
                    act_i8,
                    act_scale,
                    a_tiles_i8,
                    &self.worker_pool,
                );
            }
        }
        BitNetRecipe::dispatch_bitlinear(out, &view, act_i8, act_scale)
    }

    /// Executes a cached `BitLinear` projection using a caller-owned `128-byte`-aligned activation
    /// tile buffer from `ScratchWorkspace`, avoiding heap allocations or cache scratch mutation.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if weights are malformed, shapes mismatch, or
    /// `a_tiles_i8` is smaller than required.
    pub fn dispatch_projection_with_a_tiles(
        &mut self,
        weights: &dyn ModelWeights,
        name: &str,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        a_tiles_i8: &mut [i8],
    ) -> Result<(), K3Error> {
        let mut prepared = None;
        self.dispatch_projection_with_a_tiles_shared(
            weights,
            name,
            out,
            act_i8,
            act_scale,
            a_tiles_i8,
            &mut prepared,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal cache dispatch helper sharing prepacked activation tiles across siblings"
    )]
    pub(crate) fn dispatch_projection_with_a_tiles_shared(
        &mut self,
        weights: &dyn ModelWeights,
        name: &str,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        a_tiles_i8: &mut [i8],
        prepared_layout: &mut Option<(QuantType, usize)>,
    ) -> Result<(), K3Error> {
        let view = weights.tensor(name)?;
        let quant = view.quant();
        if is_block_repack_quant(quant) {
            let needs_prepare = *prepared_layout != Some((quant, act_i8.len()));
            if !self.populate_on_miss {
                let identity = TensorIdentity::from_view(&view);
                let Self {
                    projections,
                    worker_pool,
                    stats,
                    ..
                } = self;
                if let Some(entry) = projections.get(name)
                    && entry.identity == identity
                    && entry.matrix.rows() == out.len()
                    && entry.matrix.cols() == act_i8.len()
                {
                    stats.weight_hits += 1;
                    entry.matrix.bitlinear_gemv_with_prepared_a_tiles_pool(
                        out,
                        act_i8,
                        act_scale,
                        a_tiles_i8,
                        worker_pool,
                        needs_prepare,
                    )?;
                    *prepared_layout = Some((quant, act_i8.len()));
                    return Ok(());
                }
                return BitNetRecipe::dispatch_bitlinear(out, &view, act_i8, act_scale);
            }
            if let Some(cached) =
                self.get_or_repack_projection(name, &view, out.len(), act_i8.len())?
            {
                cached.bitlinear_gemv_with_prepared_a_tiles_pool(
                    out,
                    act_i8,
                    act_scale,
                    a_tiles_i8,
                    &self.worker_pool,
                    needs_prepare,
                )?;
                *prepared_layout = Some((quant, act_i8.len()));
                return Ok(());
            }
        }
        BitNetRecipe::dispatch_bitlinear(out, &view, act_i8, act_scale)
    }

    pub(crate) fn cached_projection_batched(
        &mut self,
        view: &TensorView<'_>,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Option<Arc<RepackedTernaryMatrix>>, K3Error> {
        if !is_block_repack_quant(view.quant()) {
            return Ok(None);
        }
        if !self.populate_on_miss {
            let identity = TensorIdentity::from_view(view);
            if let Some(entry) = self.projections.get(name)
                && entry.identity == identity
                && entry.matrix.rows() == rows
                && entry.matrix.cols() == cols
            {
                self.stats.weight_hits += 1;
                return Ok(Some(Arc::clone(&entry.matrix)));
            }
            return Ok(None);
        }
        self.get_or_repack_projection(name, view, rows, cols)
    }

    fn find_cached_table(
        &self,
        key: &str,
        identity: TensorIdentity,
        rows: usize,
        cols: usize,
        is_token_embd: bool,
    ) -> Option<&Arc<CompactLmHeadMatrix>> {
        if is_token_embd {
            if let Some(entry) = &self.token_embd
                && entry.identity == identity
                && entry.matrix.rows() == rows
                && entry.matrix.cols() == cols
            {
                return Some(&entry.matrix);
            }
            return None;
        }
        if let Some(entry) = &self.lm_head
            && entry.key == key
            && entry.identity == identity
            && entry.matrix.rows() == rows
            && entry.matrix.cols() == cols
        {
            return Some(&entry.matrix);
        }
        if let Some(embd) = &self.token_embd
            && embd.identity == identity
            && embd.matrix.rows() == rows
            && embd.matrix.cols() == cols
        {
            return Some(&embd.matrix);
        }
        None
    }

    /// Returns a compact cached handle for `token_embd.weight` or `output.weight` when within budget,
    /// sharing the same `Arc<CompactLmHeadMatrix>` whenever tied embeddings match identity.
    fn get_or_load_table(
        &mut self,
        key: &str,
        view: &TensorView<'_>,
        rows: usize,
        cols: usize,
        is_token_embd: bool,
    ) -> Result<Option<Arc<CompactLmHeadMatrix>>, K3Error> {
        let identity = TensorIdentity::from_view(view);
        if let Some(matrix) = self.find_cached_table(key, identity, rows, cols, is_token_embd) {
            let cached = Arc::clone(matrix);
            self.stats.lm_head_hits += 1;
            return Ok(Some(cached));
        }

        let estimated = estimate_compact_table_bytes(view.quant(), rows, cols);
        let prev_slot_bytes = if is_token_embd {
            self.token_embd.as_ref().map_or(0, |e| e.byte_len)
        } else {
            self.lm_head.as_ref().map_or(0, |e| e.byte_len)
        };
        let projected_total = self
            .stats
            .resident_bytes
            .saturating_sub(prev_slot_bytes)
            .saturating_add(estimated);
        if projected_total > self.max_cache_bytes {
            self.stats.budget_skips += 1;
            return Ok(None);
        }

        let (mat, unpack_calls) = CompactLmHeadMatrix::from_tensor_counted(view, rows, cols)?;
        let byte_len = mat.aligned_bytes();
        let matrix = Arc::new(mat);
        let entry = CachedLmHead {
            key: key.to_owned(),
            identity,
            matrix: Arc::clone(&matrix),
            byte_len,
        };
        if is_token_embd {
            if let Some(old) = self.token_embd.replace(entry) {
                self.stats.resident_bytes = self.stats.resident_bytes.saturating_sub(old.byte_len);
            }
        } else if let Some(old) = self.lm_head.replace(entry) {
            self.stats.resident_bytes = self.stats.resident_bytes.saturating_sub(old.byte_len);
        }
        self.stats.resident_bytes = self.stats.resident_bytes.saturating_add(byte_len);
        self.stats.lm_head_repacks += 1;
        self.stats.unpack_block_calls += unpack_calls;
        Ok(Some(matrix))
    }

    /// Reads one token embedding row into `hidden` using compact cached storage when available.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if `token_id` is out of bounds or `token_embd.weight`
    /// is invalid/missing.
    pub fn embed_token(
        &mut self,
        weights: &dyn ModelWeights,
        token_id: u32,
        hidden: &mut [f32],
    ) -> Result<(), K3Error> {
        if weights.tensor_count() == 0 {
            return BitNetRecipe::embed_token_streaming(weights, token_id, hidden);
        }
        let embd = weights.tensor("token_embd.weight")?;
        let row = usize::try_from(token_id).map_err(|_| K3Error::TensorBoundsError {
            tensor_name: "token_embd.weight".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: embd.as_bytes().len(),
            reason: format!("token_id {token_id} exceeds usize"),
        })?;
        let total_rows =
            BitNetRecipe::matrix_row_col_dims(&embd, hidden.len(), row.saturating_add(1))?;
        if !self.populate_on_miss {
            let identity = TensorIdentity::from_view(&embd);
            if let Some(compact) = self.find_cached_table(
                "token_embd.weight",
                identity,
                total_rows,
                hidden.len(),
                true,
            ) {
                let cached = Arc::clone(compact);
                self.stats.lm_head_hits += 1;
                return cached.embed_row(row, hidden);
            }
            return BitNetRecipe::decode_row_f32(&embd, row, hidden);
        }
        if let Some(compact) =
            self.get_or_load_table("token_embd.weight", &embd, total_rows, hidden.len(), true)?
        {
            return compact.embed_row(row, hidden);
        }
        BitNetRecipe::decode_row_f32(&embd, row, hidden)
    }

    /// Projects logits from `hidden` via compact cached LM-head / tied `token_embd.weight` storage,
    /// falling back to streaming when the cache budget cannot hold the table.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid shapes or missing LM-head weights.
    pub fn project_lm_head(
        &mut self,
        weights: &dyn ModelWeights,
        recipe: &BitNetRecipe,
        logits: &mut [f32],
        hidden: &[f32],
        token_seed: Option<u32>,
    ) -> Result<(), K3Error> {
        if logits.is_empty() {
            return Ok(());
        }
        let need_bytes = {
            let base = hidden
                .len()
                .saturating_mul(4)
                .saturating_add(hidden.len().div_ceil(32).saturating_mul(2 * 128 + 32))
                .max(1024);
            #[cfg(feature = "with-kernels")]
            {
                base.max(QuantizedActQ8View::scratch_bytes_for_row(hidden.len()))
            }
            #[cfg(not(feature = "with-kernels"))]
            {
                base
            }
        };
        let mut ws = ScratchWorkspace::new(need_bytes)?;
        let scope = ws.scope();
        self.project_lm_head_with_scope(weights, recipe, logits, hidden, token_seed, &scope)
    }

    /// Projects logits from `hidden` via compact cached LM-head storage using caller-owned `scope`
    /// scratch and the cache's configured [`DecodeWorkerPool`].
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] on invalid shapes, scratch exhaustion, or missing LM-head weights.
    pub fn project_lm_head_with_scope(
        &mut self,
        weights: &dyn ModelWeights,
        recipe: &BitNetRecipe,
        logits: &mut [f32],
        hidden: &[f32],
        token_seed: Option<u32>,
        scope: &ScratchScope<'_>,
    ) -> Result<(), K3Error> {
        if logits.is_empty() {
            return Ok(());
        }
        if weights.tensor_count() == 0 {
            return recipe.project_lm_head_with_scope(
                logits,
                hidden,
                token_seed,
                weights,
                Some(&self.worker_pool),
                scope,
            );
        }

        let tc = weights.tensor_count();
        let twb = weights.total_weight_bytes();
        let cached_output_absent = matches!(
            (self.anchor, self.output_weight_present),
            (Some(a), Some((oa, otc, otwb, false))) if a == oa && otc == tc && otwb == twb
        );
        let (key, head_weight) =
            if !cached_output_absent && weights.contains_tensor("output.weight") {
                if let Some(anchor) = self.anchor {
                    self.output_weight_present = Some((anchor, tc, twb, true));
                }
                ("output.weight", weights.tensor("output.weight")?)
            } else if weights.contains_tensor("token_embd.weight") {
                if !cached_output_absent && let Some(anchor) = self.anchor {
                    self.output_weight_present = Some((anchor, tc, twb, false));
                }
                ("token_embd.weight", weights.tensor("token_embd.weight")?)
            } else {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: "output.weight".to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: "neither 'output.weight' nor tied 'token_embd.weight' found in weights"
                        .to_owned(),
                });
            };

        if !self.populate_on_miss {
            let total_rows =
                BitNetRecipe::matrix_row_col_dims(&head_weight, hidden.len(), logits.len())?;
            let identity = TensorIdentity::from_view(&head_weight);
            if let Some(compact) = self.find_cached_table(
                key,
                identity,
                total_rows,
                hidden.len(),
                key == "token_embd.weight",
            ) {
                let cached = Arc::clone(compact);
                self.stats.lm_head_hits += 1;
                return cached.project_logits_with_pool_and_scope(
                    logits,
                    hidden,
                    &self.worker_pool,
                    scope,
                );
            }
            return recipe.project_lm_head_with_scope(
                logits,
                hidden,
                token_seed,
                weights,
                Some(&self.worker_pool),
                scope,
            );
        }

        if let Some(compact) =
            self.get_or_load_compact_for_head(key, &head_weight, logits.len(), hidden.len())?
        {
            return compact.project_logits_with_pool_and_scope(
                logits,
                hidden,
                &self.worker_pool,
                scope,
            );
        }
        recipe.project_lm_head_with_scope(
            logits,
            hidden,
            token_seed,
            weights,
            Some(&self.worker_pool),
            scope,
        )
    }

    fn get_or_load_compact_for_head(
        &mut self,
        key: &str,
        view: &TensorView<'_>,
        min_rows: usize,
        hidden_dim: usize,
    ) -> Result<Option<Arc<CompactLmHeadMatrix>>, K3Error> {
        if !BitNetRecipe::supports_quant_for_cache(view.quant()) {
            return Err(K3Error::TensorBoundsError {
                tensor_name: view.name().to_owned(),
                offset: view.offset(),
                byte_len: view.byte_len(),
                buffer_len: view.as_bytes().len(),
                reason: format!(
                    "unsupported quant type for BitLinear LM head: {:?}",
                    view.quant()
                ),
            });
        }
        let total_rows = BitNetRecipe::matrix_row_col_dims(view, hidden_dim, min_rows)?;
        let is_token_embd = key == "token_embd.weight";
        self.get_or_load_table(key, view, total_rows, hidden_dim, is_token_embd)
    }
}

std::thread_local! {
    static TL_BITNET_FALLBACK_WS: std::cell::RefCell<Option<ScratchWorkspace>> =
        const { std::cell::RefCell::new(None) };
}

/// Extension methods on [`BitNetRecipe`] wiring [`BitNetModelCache`] and [`BitNetVocabContract`].
impl BitNetRecipe {
    pub(crate) fn embed_token_streaming(
        weights: &dyn ModelWeights,
        token_id: u32,
        hidden: &mut [f32],
    ) -> Result<(), K3Error> {
        if weights.tensor_count() == 0 {
            #[expect(clippy::cast_precision_loss, reason = "token modulo fits in f32")]
            let base_val = ((token_id % 17) as f32) * 0.1 + 0.5;
            hidden.fill(base_val);
            return Ok(());
        }
        let embd = weights.tensor("token_embd.weight")?;
        let row = usize::try_from(token_id).map_err(|_| K3Error::TensorBoundsError {
            tensor_name: "token_embd.weight".to_owned(),
            offset: 0,
            byte_len: 0,
            buffer_len: embd.as_bytes().len(),
            reason: format!("token_id {token_id} exceeds usize"),
        })?;
        let _total_rows = Self::matrix_row_col_dims(&embd, hidden.len(), row.saturating_add(1))?;
        Self::decode_row_f32(&embd, row, hidden)
    }

    pub(crate) fn embed_token_opt(
        cache: Option<&mut BitNetModelCache>,
        weights: &dyn ModelWeights,
        token_id: u32,
        hidden: &mut [f32],
    ) -> Result<(), K3Error> {
        match cache {
            Some(c) => c.embed_token(weights, token_id, hidden),
            None => Self::embed_token_streaming(weights, token_id, hidden),
        }
    }

    pub(crate) fn load_norm_opt(
        cache: Option<&mut BitNetModelCache>,
        weights: &dyn ModelWeights,
        name: &str,
        out: &mut [f32],
    ) -> Result<(), K3Error> {
        match cache {
            Some(c) => c.load_norm_slice(weights, name, out),
            None => Self::load_norm_weight_slice(weights, name, None, out),
        }
    }

    pub(crate) fn dispatch_proj_with_a_tiles_opt(
        cache: Option<&mut BitNetModelCache>,
        weights: &dyn ModelWeights,
        name: &str,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        a_tiles_i8: &mut [i8],
    ) -> Result<(), K3Error> {
        let mut prepared = None;
        Self::dispatch_proj_with_shared_a_tiles_opt(
            cache,
            weights,
            name,
            out,
            act_i8,
            act_scale,
            a_tiles_i8,
            &mut prepared,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal BitNet decode projection helper sharing prepacked activation tiles across siblings"
    )]
    pub(crate) fn dispatch_proj_with_shared_a_tiles_opt(
        cache: Option<&mut BitNetModelCache>,
        weights: &dyn ModelWeights,
        name: &str,
        out: &mut [f32],
        act_i8: &[i8],
        act_scale: f32,
        a_tiles_i8: &mut [i8],
        prepared_layout: &mut Option<(QuantType, usize)>,
    ) -> Result<(), K3Error> {
        if let Some(c) = cache {
            c.dispatch_projection_with_a_tiles_shared(
                weights,
                name,
                out,
                act_i8,
                act_scale,
                a_tiles_i8,
                prepared_layout,
            )
        } else {
            let view = weights.tensor(name)?;
            Self::dispatch_bitlinear(out, &view, act_i8, act_scale)
        }
    }

    pub(crate) const fn supports_quant_for_cache(quant: QuantType) -> bool {
        matches!(
            quant,
            QuantType::F32
                | QuantType::F16
                | QuantType::BF16
                | QuantType::Q8_0
                | QuantType::I2_S
                | QuantType::TQ1_0
                | QuantType::TQ2_0
        )
    }

    /// Parses and validates the [`BitNetVocabContract`] against `gguf`.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::CapabilityMismatch`] if `self.vocab_size` or stop tokens fail validation.
    pub fn vocab_contract(&self, gguf: &GgufFile<'_>) -> Result<BitNetVocabContract, K3Error> {
        BitNetVocabContract::from_gguf(gguf, self.vocab_size)
    }

    /// Pre-decodes norms and repacks all ternary/Q8 projection matrices into `cache` at load time.
    ///
    /// # Errors
    ///
    /// Returns [`K3Error::TensorBoundsError`] if required tensors are missing or invalid.
    pub fn preload_cache(
        &self,
        weights: &dyn ModelWeights,
        cache: &mut BitNetModelCache,
    ) -> Result<(), K3Error> {
        cache.preload_model(self, weights)
    }

    /// Executes `prefill_step` using the caller-provided [`BitNetModelCache`].
    ///
    /// # Errors
    ///
    /// Propagates [`K3Error`] on empty prompt, KV geometry mismatch, or invalid tensors.
    pub fn prefill_step_with_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: &mut BitNetModelCache,
    ) -> Result<(), K3Error> {
        self.prefill_step_with_opt_cache(ctx, weights, Some(cache))
    }

    pub(crate) fn prefill_step_with_opt_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: Option<&mut BitNetModelCache>,
    ) -> Result<(), K3Error> {
        let _ = self.prefill_step_batched_stats(ctx, weights, cache)?;
        Ok(())
    }

    /// Executes `decode_step` using the caller-provided [`BitNetModelCache`].
    ///
    /// # Errors
    ///
    /// Propagates [`K3Error`] on missing staged decode token, KV mismatch, or invalid tensors.
    pub fn decode_step_with_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        cache: &mut BitNetModelCache,
    ) -> Result<(), K3Error> {
        self.decode_step_with_opt_cache(ctx, weights, Some(cache))
    }

    pub(crate) fn decode_step_with_opt_cache(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        mut cache: Option<&mut BitNetModelCache>,
    ) -> Result<(), K3Error> {
        let token = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: self.architecture.to_owned(),
                reason: "decode_step called without a staged decode token".to_owned(),
            })?;
        if let Some(c) = cache.as_deref_mut() {
            c.ensure_model_anchor(weights)?;
        }
        let pos = ctx.position();
        let seq_len = pos + 1;
        let has_valid_kv_view = ctx.kv_view_mut().is_some();
        let req_scratch = self.decode_scratch_bytes(seq_len);
        let run_with_ws = |active_ws: &mut ScratchWorkspace,
                           logits: &mut [f32],
                           kv_storage: &mut crate::recipe::KvStorage<'_>|
         -> Result<(), K3Error> {
            let mut ckpt = active_ws.checkpoint();
            let scope = ckpt.workspace().scope();
            let hidden = scope.alloc_f32_zeroed(self.hidden_dim.max(16))?;
            self.execute_token_step_with_scratch(
                token,
                pos,
                seq_len,
                kv_storage,
                weights,
                cache.as_deref_mut(),
                hidden,
                &scope,
            )?;
            match cache {
                Some(c) => {
                    c.project_lm_head_with_scope(weights, self, logits, hidden, Some(token), &scope)
                }
                None => self.project_lm_head_with_scope(
                    logits,
                    hidden,
                    Some(token),
                    weights,
                    None,
                    &scope,
                ),
            }
        };
        {
            let (logits, mut kv_storage, scratch_opt) = if has_valid_kv_view {
                let (logits, kv_view, scratch_opt) = ctx.logits_kv_and_scratch_mut();
                (
                    logits,
                    crate::recipe::KvStorage::View(
                        kv_view.expect("verified KvCacheView for decode step"),
                    ),
                    scratch_opt,
                )
            } else {
                let (logits, kv_raw, scratch_opt) = ctx.buffers_and_scratch_mut();
                (logits, crate::recipe::KvStorage::Raw(kv_raw), scratch_opt)
            };
            if let Some(ws) = scratch_opt {
                run_with_ws(ws, logits, &mut kv_storage)?;
            } else {
                TL_BITNET_FALLBACK_WS.with(|cell| -> Result<(), K3Error> {
                    let mut guard = cell.borrow_mut();
                    let needs_alloc = guard
                        .as_ref()
                        .is_none_or(|ws| ws.capacity_bytes() < req_scratch);
                    if needs_alloc {
                        *guard = Some(ScratchWorkspace::new(req_scratch)?);
                    }
                    let ws = guard.as_mut().expect("fallback BitNet scratch initialized");
                    ws.reset();
                    run_with_ws(ws, logits, &mut kv_storage)
                })?;
            }
        }
        ctx.advance_position(1)?;
        Ok(())
    }
}

pub(crate) const fn is_block_repack_quant(quant: QuantType) -> bool {
    matches!(
        quant,
        QuantType::TQ1_0 | QuantType::TQ2_0 | QuantType::I2_S | QuantType::Q8_0
    )
}

fn estimate_repacked_projection_bytes(quant: QuantType, rows: usize, cols: usize) -> usize {
    let block_elems = BitNetRecipe::quant_block_layout(quant).map_or(256, |(e, _, _)| e);
    let n_tiles = rows.div_ceil(TILE_N);
    let blocks_per_row = cols.div_ceil(block_elems);
    let block_k_chunks = block_elems.div_ceil(TILE_K);
    let tile_bytes = n_tiles * blocks_per_row * block_k_chunks * TILE_BYTES;
    let scale_bytes = n_tiles * blocks_per_row * TILE_N * size_of::<f32>();
    tile_bytes + scale_bytes
}

fn estimate_compact_table_bytes(quant: QuantType, rows: usize, cols: usize) -> usize {
    match quant {
        QuantType::F16 | QuantType::BF16 => rows * cols.div_ceil(64) * TILE_BYTES,
        QuantType::F32 => rows * cols.div_ceil(32) * TILE_BYTES,
        QuantType::Q8_0 | QuantType::TQ1_0 | QuantType::TQ2_0 | QuantType::I2_S => {
            estimate_repacked_projection_bytes(quant, rows, cols)
        }
        _ => rows * cols * 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::{GgufFile, QuantType};
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct TestWeights(BTreeMap<String, (QuantType, Vec<usize>, Vec<u8>)>);

    impl TestWeights {
        fn insert(&mut self, name: &str, quant: QuantType, shape: Vec<usize>, data: Vec<u8>) {
            self.0.insert(name.to_owned(), (quant, shape, data));
        }
    }

    impl ModelWeights for TestWeights {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            let (key, (q, s, d)) =
                self.0
                    .get_key_value(name)
                    .ok_or_else(|| K3Error::TensorBoundsError {
                        tensor_name: name.to_owned(),
                        offset: 0,
                        byte_len: 0,
                        buffer_len: 0,
                        reason: "missing test tensor".to_owned(),
                    })?;
            TensorView::from_bytes(key, *q, s, 0, d)
        }

        fn tensor_count(&self) -> usize {
            self.0.len()
        }

        fn total_weight_bytes(&self) -> usize {
            self.0.values().map(|(_, _, b)| b.len()).sum()
        }
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    enum KvItem<'a> {
        Str(&'a str),
        U32(u32),
        StrArray(&'a [&'a str]),
    }

    fn build_vocab_gguf(arch: &str, kvs: &[(&str, KvItem<'_>)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&((kvs.len() + 1) as u64).to_le_bytes());

        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8_u32.to_le_bytes()); // string
        push_gguf_str(&mut buf, arch);

        for (key, val) in kvs {
            push_gguf_str(&mut buf, key);
            match val {
                KvItem::Str(s) => {
                    buf.extend_from_slice(&8_u32.to_le_bytes());
                    push_gguf_str(&mut buf, s);
                }
                KvItem::U32(v) => {
                    buf.extend_from_slice(&4_u32.to_le_bytes());
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                KvItem::StrArray(items) => {
                    buf.extend_from_slice(&9_u32.to_le_bytes()); // array
                    buf.extend_from_slice(&8_u32.to_le_bytes()); // string element type
                    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in *items {
                        push_gguf_str(&mut buf, s);
                    }
                }
            }
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        buf
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = u16::try_from((bits >> 16) & 0x8000).unwrap_or(0);
        let raw_exp = i32::try_from((bits >> 23) & 0xff).unwrap_or(0);
        let exp = raw_exp - 127 + 15;
        let mant = u16::try_from((bits >> 13) & 0x3ff).unwrap_or(0);
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            let exp_u16 = u16::try_from(exp).unwrap_or(0);
            sign | (exp_u16 << 10) | mant
        }
    }

    fn make_tq1_0_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        const POW3_BE: [u16; 5] = [81, 27, 9, 3, 1];
        let bpr = cols / 256;
        let mut out = vec![0_u8; rows * bpr * 54];
        for r in 0..rows {
            for b in 0..bpr {
                let rem = u8::try_from((r + b) % 4).unwrap_or(0);
                let scale = f32_to_f16_bits(0.125 + f32::from(rem) * 0.0625);
                let boff = (r * bpr + b) * 54;
                let trit = |c: usize| -> u16 {
                    u16::try_from((r * 7 + b * 3 + c + usize::from(seed)) % 3).unwrap_or(0)
                };
                for m in 0..32 {
                    let q: u16 = (0..5).map(|n| trit(n * 32 + m) * POW3_BE[n]).sum();
                    out[boff + m] = u8::try_from((q * 256).div_ceil(243)).unwrap_or(0);
                }
                for m in 0..16 {
                    let q: u16 = (0..5).map(|n| trit(160 + n * 16 + m) * POW3_BE[n]).sum();
                    out[boff + 32 + m] = u8::try_from((q * 256).div_ceil(243)).unwrap_or(0);
                }
                for j in 0..4 {
                    let q: u16 = (0..4).map(|n| trit(240 + n * 4 + j) * POW3_BE[n]).sum();
                    out[boff + 48 + j] = u8::try_from((q * 256).div_ceil(243)).unwrap_or(0);
                }
                out[boff + 52..boff + 54].copy_from_slice(&scale.to_le_bytes());
            }
        }
        out
    }

    fn make_tq2_0_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let bpr = cols / 256;
        let mut out = vec![0_u8; rows * bpr * 66];
        for r in 0..rows {
            for b in 0..bpr {
                let rem = u8::try_from((r + b) % 3).unwrap_or(0);
                let scale = f32_to_f16_bits(0.25 + f32::from(rem) * 0.125);
                let boff = (r * bpr + b) * 66;
                for j_half in 0..2 {
                    let j = j_half * 32;
                    for m in 0..32 {
                        let mut byte = 0_u8;
                        for l in 0..4 {
                            let idx = j * 4 + l * 32 + m;
                            let code = u8::try_from((r * 5 + b + idx + usize::from(seed)) % 3)
                                .unwrap_or(0);
                            byte |= (code & 0x03) << (l * 2);
                        }
                        out[boff + j + m] = byte;
                    }
                }
                out[boff + 64..boff + 66].copy_from_slice(&scale.to_le_bytes());
            }
        }
        out
    }

    fn make_i2s_matrix(rows: usize, cols: usize, seed: u8, scale: f32) -> Vec<u8> {
        let bpr = cols / 128;
        let mut out = Vec::with_capacity(rows * bpr * 32 + 32);
        for r in 0..rows {
            for b in 0..bpr {
                for g in 0..32 {
                    let mut packed = 0_u8;
                    for slot in 0..4 {
                        let code = u8::try_from((r * 3 + b * 5 + g + slot + usize::from(seed)) % 3)
                            .unwrap_or(0);
                        packed |= (code & 0x03) << (6 - slot * 2);
                    }
                    out.push(packed);
                }
            }
        }
        let sbytes = scale.to_le_bytes();
        for _ in 0..8 {
            out.extend_from_slice(&sbytes);
        }
        out
    }

    fn make_q8_0_matrix(rows: usize, cols: usize, seed: u8) -> Vec<u8> {
        let bpr = cols / 32;
        let mut out = Vec::with_capacity(rows * bpr * 34);
        for r in 0..rows {
            for b in 0..bpr {
                let scale = f32_to_f16_bits(
                    0.0625 + f32::from(u8::try_from((r + b) % 4).unwrap_or(0)) * 0.03125,
                );
                out.extend_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    let v = i16::try_from((r * 7 + b * 3 + j + usize::from(seed)) % 21)
                        .unwrap_or(0)
                        - 10;
                    out.extend_from_slice(&[i8::try_from(v).unwrap_or(0).to_le_bytes()[0]]);
                }
            }
        }
        out
    }

    fn oracle_block_dot_i32(
        view: &TensorView<'_>,
        row: usize,
        cols: usize,
        act_i8: &[i8],
    ) -> Vec<(i32, f32)> {
        let raw = view.as_bytes();
        let (belem, bbytes, _) = BitNetRecipe::quant_block_layout(view.quant()).expect("layout");
        let bpr = cols / belem;
        let rows_in_tensor = view.shape()[1];
        let i2s_scale = if view.quant() == QuantType::I2_S {
            let p = rows_in_tensor * bpr * bbytes;
            f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]])
        } else {
            0.0
        };

        let mut res = Vec::with_capacity(bpr);
        for b in 0..bpr {
            let off = (row * bpr + b) * bbytes;
            let blk = &raw[off..off + bbytes];
            let mut w = vec![0_i8; belem];
            let scale = unpack_source_block(view.quant(), blk, i2s_scale, &mut w).expect("unpack");
            let act_sub = &act_i8[b * belem..(b + 1) * belem];
            let dot: i32 = w
                .iter()
                .zip(act_sub)
                .map(|(&wi, &ai)| i32::from(wi) * i32::from(ai))
                .sum();
            res.push((dot, scale));
        }
        res
    }

    #[test]
    fn test_repacked_ternary_bit_exact_i32_and_f32_parity_across_formats() {
        let cols = 256;
        let rows = 9; // exercises partial trailing tile (8 + 1)
        let act_i8: Vec<i8> = (0..cols)
            .map(|i| {
                let v = i16::try_from((i * 19 + 7) % 180).unwrap_or(0) - 90;
                i8::try_from(v).unwrap_or(0)
            })
            .collect();
        let act_scale = 0.03125_f32;

        for (quant, data) in [
            (QuantType::TQ1_0, make_tq1_0_matrix(rows, cols, 3)),
            (QuantType::TQ2_0, make_tq2_0_matrix(rows, cols, 5)),
            (QuantType::I2_S, make_i2s_matrix(rows, cols, 7, 0.375)),
        ] {
            let shape = [cols, rows];
            let view =
                TensorView::from_bytes("proj.weight", quant, &shape, 0, &data).expect("view");
            let (mat, unpack_calls) = RepackedTernaryMatrix::from_tensor_counted(&view, rows, cols)
                .expect("repack succeeds");
            assert_eq!(
                unpack_calls,
                u64::try_from(rows * (cols / mat.block_elems())).unwrap()
            );
            assert!(
                mat.is_128_byte_aligned(),
                "128B alignment required for {quant:?}"
            );

            for r in [0, 1, rows - 1] {
                let actual_dots = mat.dot_blocks_i32(r, &act_i8).expect("dot_blocks_i32");
                let oracle_dots = oracle_block_dot_i32(&view, r, cols, &act_i8);
                assert_eq!(actual_dots.len(), oracle_dots.len());
                for ((ad, as_), (od, os_)) in actual_dots.iter().zip(&oracle_dots) {
                    assert_eq!(ad, od, "i32 dot mismatch for {quant:?} row {r}");
                    assert_eq!(
                        as_.to_bits(),
                        os_.to_bits(),
                        "scale mismatch for {quant:?} row {r}"
                    );
                }
            }

            let mut cached_out = vec![0.0_f32; rows];
            mat.bitlinear_gemv(&mut cached_out, &act_i8, act_scale)
                .expect("gemv");

            let mut baseline_out = vec![0.0_f32; rows];
            BitNetRecipe::dispatch_bitlinear(&mut baseline_out, &view, &act_i8, act_scale)
                .expect("baseline dispatch");

            for r in 0..rows {
                assert_eq!(
                    cached_out[r].to_bits(),
                    baseline_out[r].to_bits(),
                    "bit-exact f32 output mismatch for {quant:?} row {r}"
                );
            }
        }
    }

    #[test]
    fn test_compact_lm_head_stays_compact_for_f16_and_q8() {
        let rows = 16;
        let cols = 64;
        let mut f16_bytes = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows * cols {
            let rem = f32::from(u8::try_from(i % 13).unwrap_or(0));
            f16_bytes.extend_from_slice(&f32_to_f16_bits((rem - 6.0) * 0.25).to_le_bytes());
        }
        let shape = [cols, rows];
        let view =
            TensorView::from_bytes("token_embd.weight", QuantType::F16, &shape, 0, &f16_bytes)
                .expect("view");
        let (compact, calls) =
            CompactLmHeadMatrix::from_tensor_counted(&view, rows, cols).expect("compact F16");
        assert_eq!(calls, 0);
        assert!(compact.is_128_byte_aligned());
        assert!(compact.is_compact_half());
        assert!(compact.is_compact_storage());
        assert!(
            compact.aligned_bytes() < rows * cols * 4,
            "compact F16 table must stay strictly smaller than f32 expansion"
        );

        let hidden: Vec<f32> = (0..cols)
            .map(|i| f32::from(u16::try_from(i).unwrap_or(0)) * 0.05 - 0.5)
            .collect();
        let mut logits = vec![0.0_f32; rows];
        compact
            .project_logits(&mut logits, &hidden)
            .expect("project logits");

        let mut row_tmp = vec![0.0_f32; cols];
        for (r, &actual) in logits.iter().enumerate() {
            BitNetRecipe::decode_row_f32(&view, r, &mut row_tmp).expect("decode row");
            let expected: f32 = row_tmp.iter().zip(&hidden).map(|(w, h)| w * h).sum();
            assert!(
                (actual - expected).abs() < 1e-4,
                "row {r}: {actual} vs {expected}"
            );
        }
    }

    fn build_one_layer_cache_fixture() -> (BitNetRecipe, TestWeights) {
        let mut recipe = BitNetRecipe::new_b158();
        recipe.num_layers = 1;
        recipe.hidden_dim = 32;
        recipe.ffn_dim = 32;
        recipe.n_heads_q = 2;
        recipe.n_heads_kv = 1;
        recipe.head_dim = 16;
        recipe.vocab_size = 4;

        let mut weights = TestWeights::default();
        let mut embd = Vec::with_capacity(4 * 32 * 2);
        for i in 0..4 * 32 {
            let rem = f32::from(u8::try_from(i % 11).unwrap_or(0));
            embd.extend_from_slice(&f32_to_f16_bits(rem * 0.05 - 0.2).to_le_bytes());
        }
        weights.insert("token_embd.weight", QuantType::F16, vec![32, 4], embd);

        let f32_norm: Vec<u8> = std::iter::repeat_n(1.0_f32.to_le_bytes(), 32)
            .flatten()
            .collect();
        for name in [
            "output_norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_sub_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_sub_norm.weight",
        ] {
            weights.insert(name, QuantType::F32, vec![32], f32_norm.clone());
        }
        let specs = [
            (
                "blk.0.attn_q.weight",
                vec![32, 32],
                make_q8_0_matrix(32, 32, 1),
            ),
            (
                "blk.0.attn_k.weight",
                vec![32, 16],
                make_q8_0_matrix(16, 32, 2),
            ),
            (
                "blk.0.attn_v.weight",
                vec![32, 16],
                make_q8_0_matrix(16, 32, 3),
            ),
            (
                "blk.0.attn_output.weight",
                vec![32, 32],
                make_q8_0_matrix(32, 32, 4),
            ),
            (
                "blk.0.ffn_gate.weight",
                vec![32, 32],
                make_q8_0_matrix(32, 32, 5),
            ),
            (
                "blk.0.ffn_up.weight",
                vec![32, 32],
                make_q8_0_matrix(32, 32, 6),
            ),
            (
                "blk.0.ffn_down.weight",
                vec![32, 32],
                make_q8_0_matrix(32, 32, 7),
            ),
        ];
        for (name, shape, data) in specs {
            weights.insert(name, QuantType::Q8_0, shape, data);
        }
        (recipe, weights)
    }

    #[test]
    fn test_bitnet_model_cache_hits_and_zero_reunpack_on_repeat_inference() {
        let (recipe, weights) = build_one_layer_cache_fixture();
        let mut cache = BitNetModelCache::new();
        recipe
            .preload_cache(&weights, &mut cache)
            .expect("preload succeeds");
        let after_load = cache.stats();
        assert_eq!(after_load.norm_decodes, 5);
        assert_eq!(after_load.weight_repacks, 7);
        assert_eq!(after_load.lm_head_repacks, 1);
        assert!(after_load.unpack_block_calls > 0);

        let geom = jero_core::KvGeometry::new(1, 1, 16, 4, None).expect("geom");
        let mut logits = [0.0_f32; 4];
        let mut kv_buf = vec![0.0_f32; geom.required_f32_len().expect("kv len")];
        let mut ctx = ExecutionContext::new(&[0], 4, &mut logits, &mut kv_buf)
            .expect("ctx")
            .with_kv_geometry(geom)
            .expect("kv view");
        recipe
            .prefill_step_with_cache(&mut ctx, &weights, &mut cache)
            .expect("prefill succeeds");

        ctx.prepare_decode(1).expect("prepare decode");
        recipe
            .decode_step_with_cache(&mut ctx, &weights, &mut cache)
            .expect("decode succeeds");

        let after_infer = cache.stats();
        assert_eq!(after_infer.norm_decodes, after_load.norm_decodes);
        assert_eq!(after_infer.weight_repacks, after_load.weight_repacks);
        assert_eq!(after_infer.lm_head_repacks, after_load.lm_head_repacks);
        assert_eq!(
            after_infer.unpack_block_calls, after_load.unpack_block_calls,
            "inference must not re-unpack weight blocks"
        );
        assert!(after_infer.norm_hits >= 10);
        assert!(after_infer.weight_hits >= 14);
        assert!(after_infer.lm_head_hits >= 4);

        // Compact 2-row ternary dispatch caching across TQ1_0, TQ2_0, and I2_S.
        let mut ternary_weights = TestWeights::default();
        ternary_weights.insert(
            "tq1",
            QuantType::TQ1_0,
            vec![256, 2],
            make_tq1_0_matrix(2, 256, 1),
        );
        ternary_weights.insert(
            "tq2",
            QuantType::TQ2_0,
            vec![256, 2],
            make_tq2_0_matrix(2, 256, 2),
        );
        ternary_weights.insert(
            "i2s",
            QuantType::I2_S,
            vec![128, 2],
            make_i2s_matrix(2, 128, 3, 0.25),
        );
        let mut tcache = BitNetModelCache::new();
        let act_256 = [3_i8; 256];
        for (name, cols) in [("tq1", 256), ("tq2", 256), ("i2s", 128)] {
            let mut out = [0.0_f32; 2];
            tcache
                .dispatch_projection(&ternary_weights, name, &mut out, &act_256[..cols], 0.125)
                .expect("initial ternary repack dispatch");
        }
        let mid = tcache.stats();
        assert_eq!(mid.weight_repacks, 3);
        for (name, cols) in [("tq1", 256), ("tq2", 256), ("i2s", 128)] {
            let mut out = [0.0_f32; 2];
            tcache
                .dispatch_projection(&ternary_weights, name, &mut out, &act_256[..cols], 0.125)
                .expect("cached ternary dispatch");
        }
        let fin = tcache.stats();
        assert_eq!(fin.weight_repacks, 3);
        assert_eq!(fin.weight_hits, 3);
        assert_eq!(fin.unpack_block_calls, mid.unpack_block_calls);
    }

    #[test]
    fn test_bitnet_vocab_contract_stop_bounds_and_mismatch_fail_closed() {
        let mut tokens = vec!["<pad>"; 16];
        tokens[1] = "<|begin_of_text|>";
        tokens[2] = "<|end_of_text|>";
        tokens[9] = "<|eot_id|>";
        let raw = build_vocab_gguf(
            "bitnet-b1.58",
            &[
                ("bitnet-b1.58.vocab_size", KvItem::U32(16)),
                ("tokenizer.ggml.model", KvItem::Str("gpt2")),
                ("tokenizer.ggml.tokens", KvItem::StrArray(&tokens)),
                ("tokenizer.ggml.eos_token_id", KvItem::U32(2)),
                ("tokenizer.ggml.eot_token_id", KvItem::U32(9)),
            ],
        );
        let gguf = GgufFile::parse(&raw).expect("parse gguf");
        let contract = BitNetVocabContract::from_gguf(&gguf, 16).expect("valid contract");
        assert_eq!(contract.eot_piece_token_id, Some(9));
        assert_eq!(contract.end_of_text_token_id, Some(2));
        assert!(contract.validate_stop_token(9).expect("valid stop"));
        assert!(!contract.validate_stop_token(5).expect("valid normal token"));
        assert!(
            contract.validate_stop_token(16).is_err(),
            "OOB token must fail closed"
        );
        assert!(
            contract.expect_llama3_128k_stops().is_err(),
            "16 != 128_256"
        );

        let bad_raw = build_vocab_gguf(
            "bitnet-b1.58",
            &[
                ("bitnet-b1.58.vocab_size", KvItem::U32(16)),
                ("tokenizer.ggml.eos_token_id", KvItem::U32(99)),
            ],
        );
        let bad = GgufFile::parse(&bad_raw).expect("parse");
        assert!(
            BitNetVocabContract::from_gguf(&bad, 16).is_err(),
            "EOS OOB must fail closed"
        );
    }

    #[test]
    fn test_wave4_compute_tile_dots_parity_and_worker_pool_determinism() {
        if cfg!(miri) {
            assert_eq!(default_decode_workers(), 1);
        } else {
            assert!((1..=8).contains(&default_decode_workers()));
        }

        let k_chunks = 2;
        let mut a_blk = [0_i8; 2 * TILE_BYTES];
        let mut b_blk = [0_i8; 2 * TILE_BYTES];
        for ch in 0..k_chunks {
            for k in 0..TILE_K {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "bounded small i8 test values in [-10, 10]"
                )]
                {
                    a_blk[ch * TILE_BYTES + k] = ((ch * 7 + k) % 11) as i8 - 5;
                    for j in 0..TILE_N {
                        b_blk[ch * TILE_BYTES + j * TILE_K + k] =
                            (((ch + 1) * (j + 3) + k) % 3) as i8 - 1;
                    }
                }
            }
        }
        let scalar = compute_tile_row0_dots_scalar(&a_blk, &b_blk, k_chunks);
        let active = compute_tile_row0_dots(&a_blk, &b_blk, k_chunks);
        assert_eq!(active, scalar);

        let single = DecodeWorkerPool::single();
        assert_eq!(single.worker_count(), 1);
        let parallel = DecodeWorkerPool::new(if cfg!(miri) { 2 } else { 4 });

        for len in [0_usize, 1, 7, 8, 9, 17, 33] {
            let mut ref_out = vec![0.0_f32; len];
            let mut par_out = vec![0.0_f32; len];
            single
                .par_for_each_rows(&mut ref_out, TILE_N, |row_off, chunk| {
                    for (local, slot) in chunk.iter_mut().enumerate() {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "tiny exact integer test indices <= 33"
                        )]
                        {
                            *slot = ((row_off + local) * 3 + 1) as f32 * 0.25;
                        }
                    }
                    Ok(())
                })
                .expect("single pool ok");
            parallel
                .par_for_each_rows(&mut par_out, TILE_N, |row_off, chunk| {
                    for (local, slot) in chunk.iter_mut().enumerate() {
                        #[expect(
                            clippy::cast_precision_loss,
                            reason = "tiny exact integer test indices <= 33"
                        )]
                        {
                            *slot = ((row_off + local) * 3 + 1) as f32 * 0.25;
                        }
                    }
                    Ok(())
                })
                .expect("parallel pool ok");
            for (r, p) in ref_out.iter().zip(&par_out) {
                assert_eq!(r.to_bits(), p.to_bits());
            }
        }

        let mut err_buf = [0.0_f32; 24];
        let err = parallel.par_for_each_rows(&mut err_buf, TILE_N, |row_off, _| {
            if row_off >= 8 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "bitnet".to_owned(),
                    reason: "intentional worker partition error".to_owned(),
                });
            }
            Ok(())
        });
        assert!(err.is_err());
    }

    #[test]
    fn test_wave4_cache_worker_count_clamping_and_debug() {
        let mut cache = BitNetModelCache::new().with_decode_workers(if cfg!(miri) { 1 } else { 4 });
        assert_eq!(cache.decode_workers(), if cfg!(miri) { 1 } else { 4 });
        if !cfg!(miri) {
            cache.set_decode_workers(128);
            assert_eq!(cache.decode_workers(), 64);
            cache.set_decode_workers(1);
            assert_eq!(cache.decode_workers(), 1);
        }
        let dbg = format!("{cache:?}");
        assert!(dbg.contains("decode_workers"));
        assert!(dbg.contains("explicit_workers"));
    }

    #[test]
    fn test_packed_2bit_tq2_0_and_i2_s_match_tile_reference_all_codes() {
        // Exact IEEE-754 f16 positive scales (`1/32`..`1.0`) cycling by row/block.
        const F16_SCALES: [u16; 8] = [
            0x2800, 0x2C00, 0x3000, 0x3200, 0x3400, 0x3600, 0x3800, 0x3A00,
        ];
        // Test TQ2_0 (256-elem blocks, 2 blocks/row = 512 cols, 7 rows including odd tail)
        let rows = 7_usize;
        let tq2_blocks = 2_usize;
        let tq2_cols = tq2_blocks * 256;
        let mut tq2_raw = Vec::with_capacity(rows * tq2_blocks * 66);
        for r in 0..rows {
            for b in 0..tq2_blocks {
                for i in 0..64 {
                    // Mix all four 2-bit codes (0, 1, 2, 3) across every byte position.
                    let c0 = u8::try_from((r + b + i) & 3).unwrap_or(0);
                    let c1 = u8::try_from((r + 2 * b + i + 1) & 3).unwrap_or(0);
                    let c2 = u8::try_from((3 * r + b + i + 2) & 3).unwrap_or(0);
                    let c3 = u8::try_from((r + 3 * b + i + 3) & 3).unwrap_or(0);
                    tq2_raw.push(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
                }
                let d_bits = F16_SCALES[(r + b) & 7];
                tq2_raw.extend_from_slice(&d_bits.to_le_bytes());
            }
        }
        let tq2_dims = [tq2_cols, rows];
        let tq2_view = TensorView::from_bytes("tq2.w", QuantType::TQ2_0, &tq2_dims, 0, &tq2_raw)
            .expect("tq2 view");
        let tq2_mat = RepackedTernaryMatrix::from_tensor(&tq2_view, rows, tq2_cols).expect("tq2");
        assert!(tq2_mat.has_packed_ternary());
        let act_tq2: Vec<i8> = (0..tq2_cols)
            .map(|i| {
                i8::try_from(i32::try_from((i * 17 + 5) % 255).unwrap_or(0) - 127).unwrap_or(0)
            })
            .collect();
        let act_scale = 0.015_625_f32;
        let mut packed_out = vec![0.0_f32; rows];
        let mut ref_out = vec![0.0_f32; rows];
        tq2_mat
            .bitlinear_gemv(&mut packed_out, &act_tq2, act_scale)
            .expect("tq2 packed gemv");
        for (r, slot) in ref_out.iter_mut().enumerate() {
            let dots = tq2_mat.dot_blocks_i32(r, &act_tq2).expect("tq2 ref dots");
            let mut sum = 0.0_f32;
            for (d_i32, d_scale) in dots {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "test reference matches production f32 scaling"
                )]
                {
                    sum += (d_i32 as f32) * (d_scale * act_scale);
                }
            }
            *slot = sum;
        }
        for (r, (&p, &e)) in packed_out.iter().zip(&ref_out).enumerate() {
            assert_eq!(
                p.to_bits(),
                e.to_bits(),
                "TQ2_0 mismatch at row {r}: {p} vs {e}"
            );
        }

        // End of TQ2_0 parity test.
    }

    #[test]
    fn test_packed_2bit_i2_s_match_tile_reference_all_codes() {
        let rows = 7_usize;
        let act_scale = 0.015_625_f32;
        // Test I2_S across >16 blocks (17 blocks = 2176 cols) to verify super-block flush safety.
        let i2_blocks = 17_usize;
        let i2_cols = i2_blocks * 128;
        let mut i2_raw = Vec::with_capacity(rows * i2_blocks * 32 + 32);
        for r in 0..rows {
            for b in 0..i2_blocks {
                for gp in 0..32_usize {
                    // Use extreme code 3 (+2) on block 0..16 edges to stress i16 accumulator headroom.
                    let byte = if b < 16 && gp.trailing_zeros() >= 2 {
                        0xFF_u8
                    } else {
                        let c0 = u8::try_from((r + b + gp) & 3).unwrap_or(0);
                        let c1 = u8::try_from((r + b + gp + 1) & 3).unwrap_or(0);
                        let c2 = u8::try_from((r + b + gp + 2) & 3).unwrap_or(0);
                        let c3 = u8::try_from((r + b + gp + 3) & 3).unwrap_or(0);
                        (c0 << 6) | (c1 << 4) | (c2 << 2) | c3
                    };
                    i2_raw.push(byte);
                }
            }
        }
        let i2_scale = 0.0625_f32;
        i2_raw.extend_from_slice(&i2_scale.to_le_bytes());
        i2_raw.resize(rows * i2_blocks * 32 + 32, 0);
        let i2_dims = [i2_cols, rows];
        let i2_view = TensorView::from_bytes("i2s.w", QuantType::I2_S, &i2_dims, 0, &i2_raw)
            .expect("i2s view");
        let i2_mat = RepackedTernaryMatrix::from_tensor(&i2_view, rows, i2_cols).expect("i2s");
        assert!(i2_mat.has_packed_ternary());
        let act_i2: Vec<i8> = (0..i2_cols)
            .map(|i| {
                if (i % 128) == 0 {
                    127_i8
                } else {
                    i8::try_from(i32::try_from((i * 13 + 7) % 255).unwrap_or(0) - 127).unwrap_or(0)
                }
            })
            .collect();
        let mut i2_packed_out = vec![0.0_f32; rows];
        i2_mat
            .bitlinear_gemv(&mut i2_packed_out, &act_i2, act_scale)
            .expect("i2s packed gemv");
        for (r, &p) in i2_packed_out.iter().enumerate() {
            let dots = i2_mat.dot_blocks_i32(r, &act_i2).expect("i2s ref dots");
            let total: i32 = dots.iter().map(|(d, _)| *d).sum();
            #[expect(
                clippy::cast_precision_loss,
                reason = "test reference matches production f32 scaling"
            )]
            let expected = (total as f32) * (i2_scale * act_scale);
            assert_eq!(
                p.to_bits(),
                expected.to_bits(),
                "I2_S mismatch at row {r}: {p} vs {expected}"
            );
        }
    }

    #[test]
    fn test_branchless_f16_bf16_and_unsigned_ternary_identities_exhaustive() {
        let f2m14 = 1.0_f32 / 16_384.0_f32;
        for bits in 0_u32..=0xFFFF {
            let h = u16::try_from(bits).unwrap_or(0);
            let sign = (bits >> 15) << 31;
            let abs = bits & 0x7FFF;
            let mut val = (abs << 13).wrapping_add(0x3800_0000);
            if abs < 0x0400 {
                val = (f32::from_bits(val.wrapping_add(0x0080_0000)) - f2m14).to_bits();
            }
            val |= sign;
            if abs > 0x7BFF {
                #[cfg(feature = "with-kernels")]
                {
                    val = 0;
                }
                #[cfg(not(feature = "with-kernels"))]
                {
                    val = sign | 0x3D80_0000;
                }
            }
            assert_eq!(
                val,
                BitNetRecipe::convert_f16(h).to_bits(),
                "branchless F16 mismatch for 0x{h:04x}"
            );

            let bf_bits = bits << 16;
            let bf_exp = (bf_bits << 1) >> 24;
            let bf_val = if bf_exp == 0xFF {
                #[cfg(feature = "with-kernels")]
                {
                    0
                }
                #[cfg(not(feature = "with-kernels"))]
                {
                    ((bf_bits >> 31) << 31) | 0x3D80_0000
                }
            } else {
                bf_bits
            };
            assert_eq!(
                bf_val,
                BitNetRecipe::convert_bf16(h).to_bits(),
                "branchless BF16 mismatch for 0x{h:04x}"
            );
        }

        // Verify exact identity sum((c - 1) * x) == sum(c * x) - sum(x) for all codes 0..=3 & i8.
        let mut lhs = 0_i32;
        let mut cx = 0_i32;
        let mut xs = 0_i32;
        for c in 0_i32..=3 {
            for x in -128_i32..=127 {
                lhs += (c - 1) * x;
                cx += c * x;
                xs += x;
            }
        }
        assert_eq!(lhs, cx - xs);
    }
}
