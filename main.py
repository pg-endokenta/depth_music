import time
from audio import AudioEngine, VoiceManager, load_mono_wav


def depth_to_tone(depth: int) -> int:
    """深度値(0-200)を音程(MIDIノート番号)に変換"""
    assert 0 <= depth <= 219

    tone_list = [48, 50, 52, 53, 55, 57, 59, 60, 62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79, 81, 83, 84]
    index = depth // 10
    return tone_list[index]

class ToneManager:
    def __init__(self, engine):
        self.engine = engine
        self.last_tone = None

    def check(self, tone: int) -> bool:
        if tone != self.last_tone:
            if self.last_tone is not None:
                self.engine.note_off(self.last_tone)
            self.engine.note_on(tone, velocity=100)
            self.last_tone = tone
            return True
        return False

SR = 48000          # サンプルレート
BLOCK = 128         # ブロックサイズ（小さいほど低レイテンシ・CPU重め）
MAX_VOICES = 64     # 最大同時発音
ROOT_MIDI = 69      # A4(=440Hz) を基準
SAMPLE_PATH = "assets/piano_A4.wav"
sample = load_mono_wav(SAMPLE_PATH, SR)
vm = VoiceManager(sample, ROOT_MIDI, SR, MAX_VOICES)
engine = AudioEngine(vm, SR, BLOCK)
engine.start()


red_tone_checker = ToneManager(engine=engine)
blue_tone_checker = ToneManager(engine=engine)

red_depth = 0
blue_depth = 70


while True:
    time.sleep(0.1)
    red_depth += 1
    blue_depth += 2
    red_depth %= 220
    blue_depth %= 220
    red_tone = depth_to_tone(red_depth)
    blue_tone = depth_to_tone(blue_depth)
    is_changed = red_tone_checker.check(red_tone)
    is_changed_blue = blue_tone_checker.check(blue_tone)

    print(f"Red Depth: {red_depth}, Tone: {red_tone}, Changed: {is_changed}")
    print(f"Blue Depth: {blue_depth}, Tone: {blue_tone}, Changed: {is_changed_blue}")
