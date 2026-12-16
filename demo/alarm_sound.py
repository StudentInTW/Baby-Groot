"""
alarm_sound.py
展演牆（demo/live_wall.py）的紅燈警報聲（2026/11/28 寫，Harry 11/28 定）。

- 某床一變紅燈就響（跟手機推播同時），響兩次就停：第一次「嗶聲＋英文」、第二次「嗶聲＋中文」，例如
  「Crib 3, nose and mouth hidden.」→「3號床，口鼻看不到。」。Harry 11/28–29：聲音可以、要說出幾號床口鼻看不到；
  「目前先設定警示兩次就好，一次英文，一次中文」。紅燈持續也不再響；解除後再紅才再響兩次。
- 黃燈（口鼻剛看不到、3 秒倒數中）預設不出聲（Harry 12/16）：黃燈最多 3 秒，之後不是變回綠燈就是變紅燈（變紅才響就夠）；
  叮聲卻很常響（臉轉開一下、工作人員剛靠近、床推走後確認空床那 2–10 秒），多半不用處理，容易讓人對警報麻木。
  chime=True（live_wall --chime）才叮一聲（11/29–12/15 的預設）：每次變黃叮一次，比紅燈的嗶聲輕、短；
  正在響紅燈的警報時不叮（不蓋掉），叮到一半變紅就直接換成紅燈的警報。
- 好幾床同時變紅：排隊一床一床說完（不會蓋掉正在說的）；還沒輪到就已經解除的床不說，正在說的那床解除了就停。
  離線（紫燈）不響。不做「護理師按確認」（Harry 否決）：紅燈照原本的規則，口鼻看得到 2 秒就自己解除，解除後不留標記。
- 理由：場域訪談時聽到護理師上班不用手機，只看牆上的螢幕和電腦。真的牆面螢幕測不了，先用筆電喇叭。
- 嗶聲是程式自己合成的：880 Hz 加泛音（筆電小喇叭低音出不來）、三聲＋兩聲約 1.35 秒、前後淡入淡出 8 ms 免得喀一聲。
  語音用 Windows 內建的離線語音（System.Speech：英文 Microsoft Zira、中文 Microsoft Hanhan），不連網路、沒有授權問題。
  每床每種語言一個 WAV（嗶聲＋0.25 秒＋語音，約 3.6 秒），開始時在背景合成好放系統暫存資料夾（同樣的句子第二次直接用），
  winsound 非同步播，不卡畫面。語音還沒合成好、或這台沒有那個語音時，只響嗶聲。
- 只有 Windows 會響（winsound）；其他系統印一次提醒、不響，其他照常。

單獨試聽：uv run python -m demo.alarm_sound --crib 03              （03 床變紅：英文一次、中文一次）
          uv run python -m demo.alarm_sound --chime                （黃燈的叮一聲）
          uv run python -m demo.alarm_sound --crib 03 05           （03、05 同時變紅：排隊說完）
          --voice en／zh 兩次都說同一種語言、--voice off 只有嗶聲（兩次）
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
import threading
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

RATE = 44100
TONE_HZ = 880
HARMONICS = ((1, 1.0), (2, 0.5), (3, 0.35), (4, 0.2))
PULSES = ((0.0, 0.15), (0.25, 0.15), (0.5, 0.15), (0.9, 0.15), (1.15, 0.15))   # (開始秒, 長度秒)：三聲＋兩聲
LENGTH_S = 1.35
VOLUME = 0.7       # 嗶聲是最大音量的幾成（實際大小看系統音量）
FADE_S = 0.008
GAP_S = 1.0        # 兩次之間（還有排隊的）隔幾秒
PAUSE_S = 0.25     # 嗶聲和語音之間
VOICES = {"en": ("Microsoft Zira Desktop", "Crib {n}, nose and mouth hidden."),
          "zh": ("Microsoft Hanhan Desktop", "{n}號床，口鼻看不到。")}
ORDER = {"both": ("en", "zh"), "en": ("en", "en"), "zh": ("zh", "zh"), "off": ("off", "off")}   # 每次紅燈響哪兩次
CHIME = (1320, ((1, 1.0), (2, 0.3), (3, 0.12)), 0.6, 0.22, 0.45)   # 黃燈：(Hz, 泛音, 長度秒, 衰減秒, 音量)，像輕敲一下鈴
RATE_SPEECH = 1    # System.Speech 的語速（-10～10，0 是預設）：稍微快一點，整段（嗶聲＋語音）短一點
SILENCE = 300      # 語音前後低於這個振幅的部分剪掉（SAPI 前後會留一段靜音）
TMP = Path(tempfile.gettempdir()) / "firstglance_alarm"
PS_RENDER = r"""
param([string]$Jobs)
Add-Type -AssemblyName System.Speech
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(44100, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($j in (Get-Content -Raw -Encoding UTF8 $Jobs | ConvertFrom-Json)) {
    $s = New-Object System.Speech.Synthesis.SpeechSynthesizer
    $s.SelectVoice($j.voice)
    $s.Rate = $j.rate
    $s.SetOutputToWaveFile($j.path, $fmt)
    $s.Speak($j.text)
    $s.Dispose()
}
"""


def tone():
    t = np.arange(int(RATE * LENGTH_S)) / RATE
    sig = np.zeros_like(t)
    for start, dur in PULSES:
        i0, i1 = int(start * RATE), int((start + dur) * RATE)
        tt = t[i0:i1] - start
        env = np.clip(np.minimum(tt, dur - tt) / FADE_S, 0, 1)
        sig[i0:i1] = env * sum(a * np.sin(2 * np.pi * TONE_HZ * h * tt) for h, a in HARMONICS)
    return (sig / np.abs(sig).max() * VOLUME * 32767).astype("<i2")


def chime_pcm():
    hz, harmonics, length, decay, volume = CHIME
    t = np.arange(int(RATE * length)) / RATE
    env = np.minimum(t / 0.005, 1) * np.exp(-t / decay)
    env[-int(RATE * FADE_S):] *= np.linspace(1, 0, int(RATE * FADE_S))
    sig = env * sum(a * np.sin(2 * np.pi * hz * h * t) for h, a in harmonics)
    return (sig / np.abs(sig).max() * volume * 32767).astype("<i2")


def write_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.tobytes())
    return path


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, RATE):
            raise ValueError(f"{path.name}: 格式不對")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def spoken(crib, lang):
    return VOICES[lang][1].format(n=int(crib) if str(crib).isdigit() else crib)


def render_voices(cribs, langs):
    """每床每種語言合成「嗶聲＋語音」的 WAV，回傳 {(床號, 語言): (路徑, 秒數)}。已經合成過的（同樣的語音和句子）直接用。"""
    TMP.mkdir(parents=True, exist_ok=True)
    out, jobs = {}, []
    for lang in langs:
        voice = VOICES[lang][0]
        for crib in cribs:
            text = spoken(crib, lang)
            key = hashlib.sha1(f"{voice}|{text}|{RATE_SPEECH}|{TONE_HZ}|{PULSES}|{VOLUME}|{SILENCE}".encode("utf-8")).hexdigest()[:12]
            speech, full = TMP / f"speech_{key}.wav", TMP / f"alarm_{key}.wav"
            out[(crib, lang)] = (full, speech)
            if not full.exists():
                jobs.append({"voice": voice, "text": text, "path": str(speech), "rate": RATE_SPEECH})
    if jobs:
        script, job_file = TMP / "render.ps1", TMP / "jobs.json"
        script.write_text(PS_RENDER, encoding="utf-8-sig")
        job_file.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-Jobs", str(job_file)],
                       check=True, capture_output=True, timeout=60)
    beep, gap = tone(), np.zeros(int(RATE * PAUSE_S), "<i2")
    done = {}
    for k, (full, speech) in out.items():
        if not full.exists():
            voice_pcm = read_wav(speech)
            loud = np.flatnonzero(np.abs(voice_pcm.astype(np.int32)) > SILENCE)
            if len(loud):   # 前後的靜音剪掉，各留 50 ms
                pad = int(RATE * 0.05)
                voice_pcm = voice_pcm[max(0, loud[0] - pad):loud[-1] + pad]
            write_wav(full, np.concatenate([beep, gap, voice_pcm]))
        with wave.open(str(full), "rb") as w:
            done[k] = (full, w.getnframes() / RATE)
    return done


class Alarm:
    """trigger(crib)：新的紅燈，排兩次（英文、中文），沒在響就馬上響（Analyzer 的執行緒呼叫）。
    update(red_cribs)：主迴圈每一幀呼叫：上一次響完、隔 gap_s 秒就響隊伍裡的下一個；已經解除的床從隊伍拿掉，正在說的那床解除了就停。
    yellow(crib)：變黃燈；chime=True 時叮一聲（正在響紅燈警報時不叮），預設不出聲。"""

    def __init__(self, cribs=(), voice="both", gap_s=GAP_S, enabled=True, chime=False):
        self.gap_s, self.enabled, self.voice, self.chime_on = gap_s, enabled, voice, chime
        self.kind = None   # 正在響的是 "red" 還是 "chime"
        self.chimes = 0
        self.order = ORDER[voice]
        self.lock = threading.Lock()
        self.queue = deque()               # [(床號, 語言)]
        self.playing, self.busy_until = None, 0.0   # 正在響哪一床、響到什麼時候（time.monotonic）
        self.plays = self.triggers = 0
        self.ws, self.tone_wav, self.voiced, self.voice_error = None, None, {}, None
        self.reason = "off (--no-sound)"
        if not enabled:
            return
        try:
            import winsound
        except ImportError:
            self.enabled, self.reason = False, "off (winsound only on Windows)"
            return
        try:
            TMP.mkdir(parents=True, exist_ok=True)
            self.tone_wav = write_wav(TMP / "tone.wav", tone())
            self.chime_wav, self.chime_s = write_wav(TMP / "chime.wav", chime_pcm()), CHIME[2]
        except OSError as e:
            self.enabled, self.reason = False, f"off (could not write the sound file: {e})"
            return
        self.ws, self.tone_s = winsound, LENGTH_S
        langs = sorted({lang for lang in self.order if lang != "off"})
        if langs and cribs:
            self._voice_thread = threading.Thread(target=self._render, args=(list(cribs), langs), daemon=True, name="alarm-voice")
            self._voice_thread.start()

    def _render(self, cribs, langs):
        try:
            self.voiced = render_voices(cribs, langs)
        except Exception as e:   # 沒有那個語音、PowerShell 不能跑等：只響嗶聲
            self.voice_error = f"{type(e).__name__}: {str(e)[:80]}"
            print(f"[警報聲] 語音合成不了，只響嗶聲（{self.voice_error}）", flush=True)

    def wait_voices(self, timeout=30):
        t = getattr(self, "_voice_thread", None)
        if t is not None:
            t.join(timeout)
        return bool(self.voiced)

    def describe(self):
        if not self.enabled:
            return self.reason
        names = {"en": "English", "zh": "Chinese", "off": "beep only"}
        what = " then ".join(names[x] for x in self.order)
        return (f"on (each new red: beep + crib number, {what}; then quiet until that crib is red again; "
                f"yellow: {'one soft chime' if self.chime_on else 'silent'}; offline: silent)")

    def _play(self, crib, lang, now):
        path, length = self.voiced.get((crib, lang)) or (self.tone_wav, self.tone_s)
        try:
            self.ws.PlaySound(str(path), self.ws.SND_FILENAME | self.ws.SND_ASYNC | self.ws.SND_NODEFAULT)
        except RuntimeError as e:   # 沒有音效裝置等：記一次就好，判讀照常
            if self.plays == 0:
                print(f"[警報聲] 播不出來：{e}", flush=True)
        self.plays += 1
        self.playing, self.busy_until, self.kind = crib, now + length, "red"

    def trigger(self, crib):
        if not self.enabled:
            return
        with self.lock:
            self.triggers += 1
            self.queue.extend((crib, lang) for lang in self.order)
            now = time.monotonic()
            if now >= self.busy_until or self.kind == "chime":   # 黃燈的叮聲直接換成紅燈警報
                self._play(*self.queue.popleft(), now)

    def yellow(self, crib):
        if not (self.enabled and self.chime_on):
            return
        with self.lock:
            now = time.monotonic()
            if now < self.busy_until and self.kind == "red":
                return
            try:
                self.ws.PlaySound(str(self.chime_wav), self.ws.SND_FILENAME | self.ws.SND_ASYNC | self.ws.SND_NODEFAULT)
            except RuntimeError:
                return
            self.chimes += 1
            self.playing, self.busy_until, self.kind = crib, now + self.chime_s, "chime"

    def update(self, red_cribs):
        if not self.enabled:
            return
        with self.lock:
            now, red = time.monotonic(), set(red_cribs)
            if self.queue:
                self.queue = deque(x for x in self.queue if x[0] in red)
            if now < self.busy_until:
                if self.kind == "red" and self.playing not in red:   # 正在說的那床已經解除（或暫停）：停掉
                    self.ws.PlaySound(None, 0)
                    self.busy_until = 0.0
                return
            if self.queue and now >= self.busy_until + self.gap_s:
                self._play(*self.queue.popleft(), now)

    def stop(self):
        self.update(())


def main():
    ap = argparse.ArgumentParser(description="試聽展演牆的紅燈警報聲")
    ap.add_argument("--crib", nargs="+", default=["03"], help="哪幾床同時變紅（排隊說完）")
    ap.add_argument("--voice", default="both", choices=list(ORDER))
    ap.add_argument("--chime", action="store_true", help="只試聽黃燈的叮一聲")
    args = ap.parse_args()
    alarm = Alarm(args.crib, args.voice, chime=args.chime)
    if args.chime:
        alarm.yellow(args.crib[0])
        time.sleep(CHIME[2] + 0.1)
        return
    print(f"警報聲：{alarm.describe()}")
    if not alarm.enabled:
        return
    tic = time.perf_counter()
    alarm.wait_voices()
    if args.voice != "off":
        print(f"語音合成 {time.perf_counter() - tic:.1f} 秒" + (f"；{alarm.voice_error}" if alarm.voice_error else "")
              + "".join(f"\n  {c} {lang}：{spoken(c, lang)}（{s:.1f} 秒）" for (c, lang), (_, s) in alarm.voiced.items()))
    tic = time.monotonic()
    for c in args.crib:
        alarm.trigger(c)
    while alarm.queue or time.monotonic() < alarm.busy_until:
        alarm.update(args.crib)
        time.sleep(0.03)
    print(f"響了 {alarm.plays} 次，共 {time.monotonic() - tic:.1f} 秒")


if __name__ == "__main__":
    main()
