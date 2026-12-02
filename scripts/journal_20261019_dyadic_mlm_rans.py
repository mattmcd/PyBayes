import gc
import struct
import time
import zlib
import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer


# =====================================================================
# 1. 64-Bit Streaming Escaped rANS Engine
# =====================================================================

class EscapeRANSCoder:
    """
    64-bit streaming rANS coder with raw bit-packing for out-of-top-K escapes.
    M_BITS = 14 (16,384 frequency slots).
    """
    M_BITS = 14
    M = 1 << M_BITS
    L = 1 << 31

    @staticmethod
    def encode_sequence(steps: list[tuple[int, int, int | None, int]]) -> bytes:
        state = EscapeRANSCoder.L
        words = []

        # Encode in reverse (LIFO stack order)
        for start, freq, raw_val, raw_bits in reversed(steps):
            if raw_val is not None:
                while state >= (EscapeRANSCoder.L >> raw_bits) << 32:
                    words.append(state & 0xFFFFFFFF)
                    state >>= 32
                state = (state << raw_bits) | raw_val

            x_max = ((EscapeRANSCoder.L >> EscapeRANSCoder.M_BITS) * freq) << 32
            while state >= x_max:
                words.append(state & 0xFFFFFFFF)
                state >>= 32

            state = ((state // freq) << EscapeRANSCoder.M_BITS) + (state % freq) + start

        stream_bytes = bytearray()
        stream_bytes.extend(struct.pack("<Q", state))
        for w in reversed(words):
            stream_bytes.extend(struct.pack("<I", w))
        return bytes(stream_bytes)

    @staticmethod
    def init_decoder(stream: bytes) -> tuple[int, list[int]]:
        state = struct.unpack("<Q", stream[:8])[0]
        words = [
            struct.unpack("<I", stream[i : i + 4])[0]
            for i in range(8, len(stream), 4)
        ]
        return state, words

    @staticmethod
    def decode_slot(state: int) -> int:
        return state & (EscapeRANSCoder.M - 1)

    @staticmethod
    def advance_symbol(
        state: int, start: int, freq: int, words: list[int], word_idx: int
    ) -> tuple[int, int]:
        state = (
            freq * (state >> EscapeRANSCoder.M_BITS)
            + (state & (EscapeRANSCoder.M - 1))
            - start
        )
        while state < EscapeRANSCoder.L and word_idx < len(words):
            state = (state << 32) | words[word_idx]
            word_idx += 1
        return state, word_idx

    @staticmethod
    def decode_raw_literal(
        state: int, raw_bits: int, words: list[int], word_idx: int
    ) -> tuple[int, int, int]:
        val = state & ((1 << raw_bits) - 1)
        state >>= raw_bits
        while state < EscapeRANSCoder.L and word_idx < len(words):
            state = (state << 32) | words[word_idx]
            word_idx += 1
        return val, state, word_idx


# =====================================================================
# 2. Vectorized Top-K Distribution Builder & Dyadic Scheduler
# =====================================================================

def logits_to_adaptive_cdf(
    logits_1d: np.ndarray, top_k: int = 512, m_bits: int = 14
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Quantize a single token position's logit vector into Top-K + Escape."""
    V = len(logits_1d)
    K = min(top_k, V - 1)

    # Stable float32 softmax
    shifted = logits_1d - np.max(logits_1d)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l)

    # Extract and deterministically sort Top-K indices
    top_ids = np.argpartition(-probs, K)[:K]
    top_ids = top_ids[np.argsort(-probs[top_ids])]

    top_probs = probs[top_ids]
    tail_prob = max(1.0 - float(np.sum(top_probs)), 1e-9)

    M = 1 << m_bits
    budget = M - (K + 1)

    scaled_top = (top_probs * budget).astype(np.int64) + 1
    escape_freq = max(int(round(tail_prob * budget)), 1)

    freqs = np.append(scaled_top, escape_freq)
    freqs[0] += M - int(np.sum(freqs))  # Absorb rounding residual

    cum_freq = np.zeros(len(freqs) + 1, dtype=np.int64)
    np.cumsum(freqs, out=cum_freq[1:])

    return top_ids, cum_freq, freqs, K


def generate_dyadic_schedule(length: int, max_stride: int = 4) -> list[list[int]]:
    covered = np.zeros(length, dtype=bool)
    stages = []
    stride = max_stride
    while stride >= 1:
        stage_indices = [i for i in range(0, length, stride) if not covered[i]]
        if stage_indices:
            stages.append(stage_indices)
            covered[stage_indices] = True
        stride //= 2
    return stages


class DyadicMLMCompressor:
    def __init__(
        self,
        model_id: str = "answerdotai/ModernBERT-base",  # Trained on code + prose!
        block_size: int = 128,
        context_size: int = 128,  # Unmasked prefix from prior decoded tokens
        max_stride: int = 4,      # 3 fast passes per block: stride 4 -> 2 -> 1
        top_k: int = 1024,
    ):
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        print(f"Loading MLM '{model_id}' on {self.device.upper()}...")

        torch.use_deterministic_algorithms(True, warn_only=True)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForMaskedLM.from_pretrained(model_id).to(self.device)
        self.model.eval()

        self.block_size = block_size
        self.context_size = context_size
        self.max_stride = max_stride
        self.top_k = top_k

        self.mask_id = self.tokenizer.mask_token_id
        self.bos_id = self.tokenizer.bos_token_id or self.tokenizer.cls_token_id
        self.eos_id = self.tokenizer.eos_token_id or self.tokenizer.sep_token_id
        self.vocab_size = self.tokenizer.vocab_size
        self.raw_bits = int(np.ceil(np.log2(self.vocab_size)))

    @torch.no_grad()
    def _predict_block_logits(self, prefix_context: list[int], masked_block: list[int]) -> np.ndarray:
        """
        Prepends unmasked `prefix_context` from the previous block so the MLM
        has rich vocabulary memory and stays inside its low-mask-ratio training regime.
        """
        seq = [self.bos_id] + prefix_context + masked_block + [self.eos_id]
        inp = torch.tensor([seq], dtype=torch.long, device=self.device)
        out_logits = self.model(inp).logits[0]

        # Slice out only the positions corresponding to `masked_block`
        start_idx = 1 + len(prefix_context)
        end_idx = start_idx + len(masked_block)
        return out_logits[start_idx:end_idx, :].to(torch.float32).cpu().numpy()

    def compress(self, text: str) -> bytes:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        if not tokens:
            return b""

        total_tokens = len(tokens)
        num_blocks = (total_tokens + self.block_size - 1) // self.block_size
        encoding_steps = []
        escapes_triggered = 0
        forward_passes = 0

        # Track per-stage escapes to see the bidirectional infilling effect!
        stage_escapes = {}
        stage_totals = {}

        print(
            f"Compressing {total_tokens} tokens across {num_blocks} blocks "
            f"(Block={self.block_size}, Prefix={self.context_size}, MaxStride={self.max_stride})..."
        )

        for b_idx in range(num_blocks):
            start_pos = b_idx * self.block_size
            block_tokens = tokens[start_pos : start_pos + self.block_size]
            # Grab already-seen tokens before this block as unmasked context
            ctx_start = max(0, start_pos - self.context_size)
            prefix_context = tokens[ctx_start:start_pos]

            B = len(block_tokens)
            canvas = [self.mask_id] * B
            stages = generate_dyadic_schedule(B, self.max_stride)

            for s_idx, stage_indices in enumerate(stages):
                block_logits = self._predict_block_logits(prefix_context, canvas)
                forward_passes += 1

                stage_escapes.setdefault(s_idx, 0)
                stage_totals.setdefault(s_idx, 0)

                for pos in stage_indices:
                    target_token = block_tokens[pos]
                    top_ids, cum_freq, freqs, escape_idx = logits_to_adaptive_cdf(
                        block_logits[pos], top_k=self.top_k, m_bits=EscapeRANSCoder.M_BITS
                    )

                    stage_totals[s_idx] += 1
                    match = np.where(top_ids == target_token)[0]
                    if len(match) > 0:
                        idx = int(match[0])
                        encoding_steps.append((int(cum_freq[idx]), int(freqs[idx]), None, 0))
                    else:
                        escapes_triggered += 1
                        stage_escapes[s_idx] += 1
                        encoding_steps.append((
                            int(cum_freq[escape_idx]),
                            int(freqs[escape_idx]),
                            target_token,
                            self.raw_bits,
                        ))

                for pos in stage_indices:
                    canvas[pos] = block_tokens[pos]

        print(f"  Completed in {forward_passes} parallel GPU passes!")
        for s_idx in sorted(stage_totals.keys()):
            rate = stage_escapes[s_idx] / max(stage_totals[s_idx], 1)
            print(f"    Stage {s_idx} ({stage_totals[s_idx]:>4} tokens) Escape Rate: {rate:>6.2%}")
        print(f"  Overall Escape Rate: {escapes_triggered / total_tokens:.2%}")

        payload = EscapeRANSCoder.encode_sequence(encoding_steps)
        header = struct.pack(
            ">IIIII", total_tokens, self.block_size, self.context_size, self.max_stride, self.top_k
        )
        return header + payload

    def decompress(self, payload: bytes) -> str:
        if len(payload) < 20:
            return ""

        total_tokens, block_size, context_size, max_stride, top_k = struct.unpack(
            ">IIIII", payload[:20]
        )
        bitstream = payload[20:]

        state, words = EscapeRANSCoder.init_decoder(bitstream)
        word_idx = 0

        num_blocks = (total_tokens + block_size - 1) // block_size
        decoded_tokens = []

        print(f"Decompressing {total_tokens} tokens in parallel dyadic stages...")

        for b_idx in range(num_blocks):
            B = min(block_size, total_tokens - b_idx * block_size)
            # Use already-decoded tokens as unmasked prefix context!
            prefix_context = decoded_tokens[-context_size:] if context_size > 0 else []

            canvas = [self.mask_id] * B
            stages = generate_dyadic_schedule(B, max_stride)

            for stage_indices in stages:
                block_logits = self._predict_block_logits(prefix_context, canvas)

                for pos in stage_indices:
                    top_ids, cum_freq, freqs, escape_idx = logits_to_adaptive_cdf(
                        block_logits[pos], top_k=top_k, m_bits=EscapeRANSCoder.M_BITS
                    )

                    slot = EscapeRANSCoder.decode_slot(state)
                    symbol_idx = int(np.searchsorted(cum_freq, slot, side="right") - 1)

                    start = int(cum_freq[symbol_idx])
                    freq = int(freqs[symbol_idx])
                    state, word_idx = EscapeRANSCoder.advance_symbol(
                        state, start, freq, words, word_idx
                    )

                    if symbol_idx == escape_idx:
                        token_id, state, word_idx = EscapeRANSCoder.decode_raw_literal(
                            state, self.raw_bits, words, word_idx
                        )
                    else:
                        token_id = int(top_ids[symbol_idx])

                    canvas[pos] = token_id

            decoded_tokens.extend(canvas)

        return self.tokenizer.decode(decoded_tokens, skip_special_tokens=True)

    def close(self):
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

# =====================================================================
# 4. Self-Compression Benchmark
# =====================================================================

if __name__ == "__main__":
    with open(__file__, "r", encoding="utf-8") as f:
        source_code = f.read()

    raw_bytes = source_code.encode("utf-8")
    zlib_bytes = zlib.compress(raw_bytes, level=9)

    with DyadicMLMCompressor(
        model_id="roberta-base", block_size=256, max_stride=16, top_k=512
    ) as compressor:
        t0 = time.perf_counter()
        compressed = compressor.compress(source_code)
        t_enc = time.perf_counter() - t0

        t1 = time.perf_counter()
        recovered = compressor.decompress(compressed)
        t_dec = time.perf_counter() - t1

    match = recovered == source_code
    print("\n" + "=" * 72)
    print(f"Exact Round-Trip Verification : {match}")
    print("-" * 72)
    print(f"Original UTF-8 Size           : {len(raw_bytes):>8} bytes (100.00% | 8.00 bpc)")
    print(
        f"zlib (level 9)                : {len(zlib_bytes):>8} bytes "
        f"({len(zlib_bytes)/len(raw_bytes):>6.2%} | {(len(zlib_bytes)*8)/len(source_code):.2f} bpc)"
    )
    print(
        f"Dyadic MLM + Escape-rANS      : {len(compressed):>8} bytes "
        f"({len(compressed)/len(raw_bytes):>6.2%} | {(len(compressed)*8)/len(source_code):.2f} bpc)"
    )
    print("-" * 72)
    print(f"Encode Time                   : {t_enc:>8.2f} s ({len(raw_bytes)/t_enc:,.0f} B/s)")
    print(f"Decode Time                   : {t_dec:>8.2f} s ({len(raw_bytes)/t_dec:,.0f} B/s)")
    print("=" * 72)