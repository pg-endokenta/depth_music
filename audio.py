import time
import queue
from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import sounddevice as sd
import soundfile as sf

# ====== 基本設定 ======
SR = 48000          # サンプルレート
BLOCK = 128         # ブロックサイズ（小さいほど低レイテンシ・CPU重め）
MAX_VOICES = 64     # 最大同時発音
ROOT_MIDI = 69      # A4(=440Hz) を基準
SAMPLE_PATH = "assets/piano_A4.wav"  # 差し替え可（モノラル推奨）

# ====== ユーティリティ ======
def midi_to_freq(m: int) -> float:
    return 440.0 * (2.0 ** ((m - 69) / 12.0))

def semitone_ratio(m: int, root_midi: int) -> float:
    return 2.0 ** ((m - root_midi) / 12.0)

def load_mono_wav(path: str, target_sr: int) -> np.ndarray:
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != target_sr:
            # 超シンプルなリサンプル（実サービスでは resampy/soxr 等推奨）
            ratio = target_sr / sr
            idx = np.arange(0, int(len(mono) * ratio), dtype=np.float32) / ratio
            idx_floor = np.floor(idx).astype(np.int64)
            idx_ceil = np.clip(idx_floor + 1, 0, len(mono)-1)
            frac = idx - idx_floor
            mono = (1 - frac) * mono[idx_floor] + frac * mono[idx_ceil]
        return mono.astype(np.float32)
    except Exception:
        # フォールバック：基準音A4の1秒正弦波（ループさせる）
        t = np.arange(0, target_sr, dtype=np.float32) / target_sr
        tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
        return tone.astype(np.float32)

# ====== エンベロープ ======
@dataclass
class ADSR:
    attack: float = 0.005   # 秒
    decay: float = 0.05
    sustain: float = 0.7    # 0..1
    release: float = 0.2

    def coeffs(self, sr: int):
        return (
            max(1, int(self.attack * sr)),
            max(1, int(self.decay * sr)),
            self.sustain,
            max(1, int(self.release * sr)),
        )

# ====== Voice ======
class Voice:
    def __init__(self, sample: np.ndarray, root_midi: int, sr: int):
        self.sample = sample
        self.root_midi = root_midi
        self.sr = sr
        self.pos = 0.0
        self.step = 1.0
        self.gain = 0.0
        self.env = ADSR()
        self.env_a, self.env_d, self.env_s, self.env_r = self.env.coeffs(sr)
        self.phase = "idle"  # "idle" | "attack" | "decay" | "sustain" | "release"
        self.active = False
        self.note = None

    def note_on(self, midi_note: int, velocity: int):
        self.note = midi_note
        # ピッチ変更：基準サンプルを線形補間で移調
        pitch = semitone_ratio(midi_note, self.root_midi)
        self.step = pitch
        # エンベロープ初期化
        self.pos = 0.0
        self.phase = "attack"
        self.gain = 0.0
        self.active = True
        # ベロシティ(1..127)を音量に反映（対数気味）
        self.vel_gain = (velocity / 127.0) ** 1.0

    def note_off(self):
        if self.active and self.phase != "idle":
            self.phase = "release"
            # release開始時点のgainを保持（単純化）

    def render(self, frames: int) -> np.ndarray:
        if not self.active:
            return np.zeros(frames, dtype=np.float32)

        out = np.zeros(frames, dtype=np.float32)
        s = self.sample
        n = len(s)

        for i in range(frames):
            ip = int(self.pos)
            if ip >= n - 1:
                # ループせず終了（ピアノ想定）
                self.phase = "release"
                # releaseが終われば停止
                # （pos超過でも無音でreleaseカウントを進める）
                val = 0.0
            else:
                frac = self.pos - ip
                val = (1.0 - frac) * s[ip] + frac * s[ip + 1]

            # --- エンベロープ ---
            if self.phase == "attack":
                self.gain += 1.0 / self.env_a
                if self.gain >= 1.0:
                    self.gain = 1.0
                    self.phase = "decay"
            elif self.phase == "decay":
                # 線形で sustain まで
                self.gain -= (1.0 - self.env_s) / self.env_d
                if self.gain <= self.env_s:
                    self.gain = self.env_s
                    self.phase = "sustain"
            elif self.phase == "sustain":
                self.gain = self.env_s
            elif self.phase == "release":
                self.gain -= 1.0 / self.env_r
                if self.gain <= 0.0:
                    self.gain = 0.0
                    self.active = False
                    self.phase = "idle"

            out[i] = val * self.gain * self.vel_gain
            self.pos += self.step

        return out

# ====== VoiceManager ======
class VoiceManager:
    def __init__(self, sample: np.ndarray, root_midi: int, sr: int, max_voices: int):
        self.voices: List[Voice] = [Voice(sample, root_midi, sr) for _ in range(max_voices)]

    def note_on(self, midi_note: int, velocity: int):
        # 空きVoiceを探す
        for v in self.voices:
            if not v.active:
                v.note_on(midi_note, velocity)
                return
        # 空きが無ければ最小ゲインのVoiceを奪う
        victim = min(self.voices, key=lambda x: x.gain if x.active else -1.0)
        victim.note_on(midi_note, velocity)

    def note_off(self, midi_note: int):
        for v in self.voices:
            if v.active and v.note == midi_note and v.phase != "release":
                v.note_off()
                return

    def render(self, frames: int) -> np.ndarray:
        mix = np.zeros(frames, dtype=np.float32)
        any_active = False
        for v in self.voices:
            if v.active:
                any_active = True
                mix += v.render(frames)
        # ソフトクリップ（過大時の耳障り軽減）
        # 係数は適宜調整
        return np.tanh(mix * 1.5).astype(np.float32)

# ====== AudioEngine（コールバック） ======
class AudioEngine:
    def __init__(self, vm: VoiceManager, sr: int, block: int):
        self.vm = vm
        self.sr = sr
        self.block = block
        self.ev_q: "queue.SimpleQueue[tuple]" = queue.SimpleQueue()
        self.stream: Optional[sd.OutputStream] = None

    def start(self):
        self.stream = sd.OutputStream(
            samplerate=self.sr,
            blocksize=self.block,
            channels=1,
            dtype="float32",
            latency="low",
            callback=self._callback,
        )
        self.stream.start()

    def stop(self):
        if self.stream:
            self.stream.stop()
            self.stream.close()

    def _drain_events(self):
        # コールバック内でキューを空にする（ノンブロッキング）
        while True:
            try:
                ev = self.ev_q.get_nowait()
            except queue.Empty:
                break
            etype = ev[0]
            if etype == "on":
                _, n, vel = ev
                self.vm.note_on(n, vel)
            elif etype == "off":
                _, n = ev
                self.vm.note_off(n)

    def _callback(self, outdata, frames, time_info, status):
        # 先にイベント処理
        self._drain_events()
        # レンダリング
        out = self.vm.render(frames)
        outdata[:, 0] = out  # mono

    # スレッド安全なNote API
    def note_on(self, midi_note: int, velocity: int = 100):
        self.ev_q.put(("on", midi_note, velocity))

    def note_off(self, midi_note: int):
        self.ev_q.put(("off", midi_note))

# ====== 動作テスト ======
if __name__ == "__main__":
    sample = load_mono_wav(SAMPLE_PATH, SR)
    vm = VoiceManager(sample, ROOT_MIDI, SR, MAX_VOICES)
    engine = AudioEngine(vm, SR, BLOCK)
    engine.start()

    try:
        # ドレミファソラシドを3オクターブ分演奏
        midi_note = 60  # C4
        engine.note_on(midi_note, 110)
        # engine.note_on(midi_note, 90)
        time.sleep(0.35)
        engine.note_off(midi_note)
        # 余韻確保
        time.sleep(3)
    finally:
        engine.stop()
