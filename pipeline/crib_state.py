"""
pipeline/crib_state.py
每張床的狀態機：crib_detect.py 每幀判「口鼻看不看得到」，這裡決定燈號。

AlertState：連續 on 秒看不到口鼻 → 警示；連續 off 秒看得到 → 解除（預設 3／2 秒）。

CribState（2026/10/10，原型）：每床鏡頭再加照護中暫停計時、空床不響。
每床鏡頭只拍一張床，床位模式「找不到臉就算看不到」→ 寶寶被抱去餵奶、拍嗝後，空床一定響（補拍影片 2/2）。
不讓護理師每次抱走都手動標記（太增加負擔），改成：
  1. 大人在床邊 → 照護中：不累積「看不到」的時間。判法：床位邊緣一圈有明顯移動（大人一定從畫面邊緣伸手進來），
     連續 3 幀有 2 幀以上就算，動作停了 CARE_HOLD 秒才算離開。先扣掉整個畫面的平移（鏡頭晃動）再比：
     手機拍的 IMG_8429 會晃，不扣的話沒有手的片段有 17% 幀被當成有人在動，扣掉後 5%（剩下的是有人在調整手機）。
     已經在響的警示不會因為有人在動而解除（移動也可能是寶寶在掙扎）；要嘛臉重新看得到，要嘛判成空床。
  2. 大人離開後 ARM 秒內，臉不見、而且畫面跟這張床的空床參考畫面相符連續 CONFIRM 秒 → 空床（灰燈）。
     「相符」＝床位切成 GRID×GRID 格，每一格跟參考畫面的平均色差都 < EMPTY_TH（local_diff）。
     2026/11/28 Harry 定（原本是整張床的平均色差）：11/11 第一間月子中心那支，被子蓋過口鼻、只露眼睛和頭髮時，
     白被子、白床墊讓整床平均掉到 14 以下，危險被判成空床 4.4 秒；改成每一格後那段最大格 65.7，不會再判成空床。
     代價：床上多了東西（例如床尾放了箱子）就不判空床、繼續計時（寧可多響）。
     正在紅燈時、開機後還沒看過臉也還沒有大人來過時，相符要連續 CONFIRM_LONG 秒才判空床（同一天定）。
     不能只看「抓不到嬰兒」：空床上 RTMO 會在皺床單上找到人，被蓋住的寶寶又常常抓不到人，兩邊都會錯。
  3. 沒有大人來過就不可能變空床（寶寶不會自己離開）：看到臉之後就關掉空床判定，直到下一次有大人來。
     開機時還沒看過臉，允許直接判空床。
  不確定就走一般 3 秒計時——寧可多叫一次。

EdgeFeatures 每幀算兩個便宜的特徵（都在縮成長邊 160 像素的小圖上算，比找臉便宜得多）：
  床位邊緣一圈的移動量（跟前一幀比）、跟空床參考畫面的色差。空床參考畫面是安裝時拍一張。
評估見 evaluation/crib_context.py。

Liveness（2026/11/23）：每床的判讀心跳 → 離線狀態（紫燈）。晶片會從 USB 掉下來（hailo/結果.md「裝置斷線」），
子程序重開那 1–2 秒、卡住時單床最長約 7.6 秒（11/29 8 床牆面實測；11/28 以前逾時 12 秒時約 13.5 秒）、裝置回不來時一直都沒有判讀；判讀出錯也一樣。這時候不能停在最後一個燈號
（最危險的是停在綠燈），要讓護理師知道「這床現在沒人在看」。用牆上時鐘算：超過 OFFLINE_AFTER 秒沒有完成判讀、
或最近一次判讀出錯 → 離線；下一次判讀成功就恢復。離線期間 CribState 不動；判讀的這一幀跟上一次判讀的幀
（畫面時間）隔超過 OFFLINE_AFTER 秒時，update 之前先呼叫 CribState.resume() 和 EdgeFeatures.reset()：斷線前的移動紀錄作廢（隔了十幾秒的兩幀拿來比「床邊有沒有動」不準：11/23 晶片卡住 12 秒的測試，
恢復後把斷線前有手的那幀跟現在比，判成大人在床邊、暫停計時，臉朝下的娃娃變藍燈），離線那段當作看不到：
恢復時口鼻看不到就從斷線前最後一次判讀算起（通常馬上紅燈），寧可多叫一次。
例外（2026/11/29，Harry 同意）：斷線前最後一次判讀是照護中（量到大人在床邊的移動）、而且空檔不超過 CARE_GAP_MAX 秒時，
當作大人還在：離線那段不算看不到，恢復後再給 CARE_HOLD 秒等新的移動（恢復那一幀不跟斷線前比移動，移動一定是 0）。
起因：11/29 展演 8 床時主機 CPU 被別的工作佔滿，每床 2.2–2.6 秒才判一次，工作人員整理床鋪（照護中）的那床
每次恢復都從斷線前算起、直接紅燈。只接一次：接上的照護中不算量到的移動，連續離線時下一次恢復照一般規則，不會一直暫停下去。
代價：大人剛好在離線那幾秒裡離開、寶寶口鼻被蓋住時，紅燈比沒有離線時晚，最多約 CARE_GAP_MAX＋CARE_HOLD 秒再加判讀間隔
（308 床、另一間月子中心的影片插空檔重算：每秒 5 幀最多晚 6.2 秒、每秒 1 幀 7 秒；outputs/offline_resume，不進 repo）。

FreezeCheck（2026/11/29 Harry 定）：鏡頭畫面凍結。串流還在送畫面、但畫面卡住不動時，判讀照常完成、Liveness 看不出來，
燈號會停在卡住前的判定（最危險的是停在綠燈）。真的鏡頭畫面一定有雜訊：扣掉時間浮水印，連續 FREEZE_S 秒每個像素都一樣，
就當作凍結 → 跟離線一樣（紫燈、不出聲、不判讀、狀態機不動）；畫面又動了就照離線恢復的規則接回去。
"""

import math
import os
import time
from collections import deque

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")  # 要在 import cv2 前設

import cv2
import numpy as np

SMALL = 160          # 特徵小圖的長邊
BAND = 0.12          # 床位邊緣一圈的寬度（床位寬、高的比例）
PIXEL_TH = 25        # 灰階差超過這麼多算「這個像素在動」
MOTION_TH = 0.02     # 邊緣一圈有這麼多比例的像素在動，這一幀算「邊緣有動作」
BLIP = 2             # 口鼻要連續看得到這麼多秒，才把「看不到」的計時歸零（AlertState 的 blip）。2026/11/29 Harry 定（原本 1 秒）：
                     # 口鼻一直被蓋住、但斷斷續續有假臉（例如每 3 秒 1.2 秒）時，1 秒規則永遠不響、2 秒規則 3 秒就響；
                     # 代價是 34 支娃娃影片每秒 5 幀誤報 6→7/51（側臉漏一兩幀被接起來，紅約 1.6 秒），危險、黃燈不變
CARE_HOLD = 1.5      # 動作停了幾秒才算大人離開
ARM = 10             # 大人離開後幾秒內允許判空床
EMPTY_TH = 14        # 每一格跟空床參考的平均色差都低於這個才算「相符」。數字是 10/10 用整床平均定的（IMG_8432：空床 3.9–9.4，
                     # 有娃娃的片段最低 19.4），11/28 改成每一格時沿用、沒有在場域影片上調；308 床乾淨空床最大格 13.6，餘裕小，
                     # 要用固定鏡頭的影片重定
GRID = 8             # 「相符」看幾×幾格（新生兒頭寬約 12 公分、床約 70×45 公分，8×8 一格約 9×6 公分）
CONFIRM = 2          # 相符要持續幾秒才判空床（比 3 秒警示短，才不會先閃紅燈）
CONFIRM_LONG = 10    # 正在紅燈、或開機後還沒看過臉也還沒有大人來過時，相符要持續這麼多秒才判空床
OFFLINE_AFTER = 2.0  # 超過這麼多秒沒有完成判讀 → 離線。平常每床 0.4–0.5 秒判一次，一次一張 18 小時單床最長 0.8 秒
                     # 沒判讀；合批 4 斷線救回最長 1.9 秒。超過 2 秒的空檔會讓 3 秒警示晚 2 秒以上，就要顯示出來
FREEZE_S = 3.0       # 畫面（扣掉時間浮水印）連續這麼多秒每個像素都一樣 → 凍結（見檔頭 FreezeCheck）
FREEZE_W = 320       # 比之前先縮成寬這麼多的灰階
CARE_GAP_MAX = 5.0   # 斷線前是照護中、空檔不超過這麼多秒，恢復後照護中接著算（見檔頭 Liveness）。量過的空檔：CPU 被佔滿 2.2–2.6 秒、
                     # 8 床晶片斷線救回 3.3 秒、25 床一次一張輪流最長 4.1 秒（11/28）；晶片卡住單床最長 6.8–7.6 秒（11/29 實測）的照一般規則


class AlertState:
    """一個床位的警示狀態機：連續 on 秒看不到口鼻 → 警示；連續 off 秒看得到 → 解除。
    防閃爍（context.md §8 第 5 項）：看得到要持續 blip 秒以上，才會把「看不到」的計時歸零
    ——偶爾冒出一幀假臉，不會讓計時重來。主流程和評估都用 BLIP（2026/11/29 起 2 秒）。"""

    def __init__(self, on, off, blip):
        self.on, self.off, self.blip = on, off, blip
        self.alert, self.since_hidden, self.since_visible = False, None, None

    def update(self, t, hidden):
        if hidden:
            self.since_visible = None
            self.since_hidden = t if self.since_hidden is None else self.since_hidden
        else:
            self.since_visible = t if self.since_visible is None else self.since_visible
            if t - self.since_visible >= self.blip - 1e-6:
                self.since_hidden = None
            if t - self.since_visible >= self.off - 1e-6:
                self.alert = False
        if self.since_hidden is not None and t - self.since_hidden >= self.on - 1e-6:
            self.alert = True
        return self.alert


class CribState:
    """一張床的狀態：ok（綠）／alert（紅）／care（照護中，暫停計時）／empty（空床，灰）。"""

    def __init__(self, on=3, off=2, blip=BLIP):
        self.alarm = AlertState(on, off, blip)
        self.recent = deque(maxlen=3)
        self.last_motion = None
        self.arm_deadline = math.inf   # 開機時還沒看過臉：允許判空床
        self.match_since = None
        self.empty = False
        self.gap_from = None
        self.care_gap = False          # 斷線前最後一次判讀是不是照護中（resume 記下，恢復那一次 update 用）
        self.care_until = -math.inf    # 斷線恢復時接上的照護中到什麼時候

    def resume(self, t_last):
        """離線恢復、下一次 update 之前呼叫；t_last 是離線前最後一次判讀的時間（跟 update 的 t 同一個時鐘）。見檔頭 Liveness。
        照護中只看量到的移動（last_motion），不看上一次斷線接上的（care_until）：連續離線時不會一直接下去。"""
        self.care_gap = self.last_motion is not None and t_last - self.last_motion < CARE_HOLD
        self.recent.clear()
        self.last_motion = None
        self.match_since = None
        self.gap_from = t_last

    def adult(self, t):
        """t 這一刻算不算大人在床邊（照護中）：量到的移動停了不到 CARE_HOLD 秒，或斷線恢復時接上的照護中。"""
        return (self.last_motion is not None and t - self.last_motion < CARE_HOLD) or t < self.care_until

    def update(self, t, hidden, motion, ref_diff):
        if self.gap_from is not None:   # 離線剛恢復
            if self.care_gap and t - self.gap_from <= CARE_GAP_MAX + 1e-6:
                self.care_until = t + CARE_HOLD   # 斷線前大人在床邊、空檔不長：當作大人還在，離線那段不算看不到
            elif hidden and not self.empty and self.alarm.since_hidden is None:   # 離線那段當作看不到
                self.alarm.since_hidden, self.alarm.since_visible = self.gap_from, None
            self.gap_from, self.care_gap = None, False
        self.recent.append(motion >= MOTION_TH)
        if sum(self.recent) >= 2:
            self.last_motion = t
        if self.adult(t):
            self.empty, self.match_since = False, None
            self.arm_deadline = t + ARM
            if hidden:  # 暫停：照護中看不到臉不算時間；已經在響的不解除
                self.alarm.since_hidden = self.alarm.since_visible = None
            else:
                self.alarm.update(t, False)
            return "alert" if self.alarm.alert else "care"

        matches = ref_diff is not None and ref_diff < EMPTY_TH
        if self.empty:
            if hidden and matches:
                return "empty"
            self.empty = False  # 看到臉、或床上多了東西 → 回到一般監看
        if hidden and matches and (t <= self.arm_deadline or self.match_since is not None):
            self.match_since = t if self.match_since is None else self.match_since
            # 正在紅燈（可能是蓋住的寶寶，大人只是來看一下）、開機後還沒看過臉也沒有大人來過：要像空床更久才轉灰
            need = CONFIRM_LONG if self.alarm.alert or self.arm_deadline == math.inf else CONFIRM
            if t - self.match_since >= need - 1e-6:
                self.empty, self.match_since = True, None
                self.alarm = AlertState(self.alarm.on, self.alarm.off, self.alarm.blip)
                return "empty"
        else:
            self.match_since = None
        alert = self.alarm.update(t, hidden)
        if not hidden:
            self.arm_deadline = -math.inf  # 寶寶在床上：要等下一次有大人來，才可能變空床
        return "alert" if alert else "ok"


class Liveness:
    """一張床的判讀心跳（見檔頭）。判讀成功呼叫 ok()、出錯呼叫 fail(錯誤)；顯示前問 offline()。
    用牆上時鐘（time.monotonic），不是影片時間：晶片卡住時判讀不會回來，影片時間也就不會前進。
    剛開機還沒判讀過時，從建立的時間開始算。"""

    def __init__(self, after=OFFLINE_AFTER, clock=time.monotonic):
        self.after, self.clock = after, clock
        self.last_ok, self.error = clock(), None

    def ok(self):
        self.last_ok, self.error = self.clock(), None

    def fail(self, err):
        self.error = f"{type(err).__name__}: {err}" if isinstance(err, BaseException) else str(err)

    def silent_for(self):
        """距離上次判讀成功幾秒。"""
        return self.clock() - self.last_ok

    def offline(self):
        return self.error is not None or self.silent_for() > self.after


class FreezeCheck:
    """一路鏡頭的畫面凍結偵測（見檔頭）。每次判讀前給一幀和畫面時間，回傳這一幀是不是凍結。
    osd：時間浮水印的框（整張畫面的比例 x0, y0, x1, y1；每支鏡頭位置不同，安裝時跟床位一起框，床位檔的 osd_* 欄），
    比的時候扣掉（多扣一圈）；沒有浮水印給 None。
    驗證（outputs/freeze/，不進 repo）：308 床 3 支、另一間月子中心 1 支錄影，正常畫面 0 次誤判；同一幀重複 30 秒，3.2 秒抓到。
    只在我們存的、重新壓縮過的錄影上測過；很省頻寬的壓縮在完全靜止的畫面上可能連續解出一模一樣的圖，要在真的串流上確認。"""

    def __init__(self, osd=None, hold=FREEZE_S):
        self.osd, self.hold = osd, hold
        self.prev, self.mask, self.same_since = None, None, None

    def update(self, frame, t):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape
        small = cv2.resize(gray, (FREEZE_W, max(1, round(h * FREEZE_W / w))), interpolation=cv2.INTER_AREA)
        if self.mask is None or self.mask.shape != small.shape:   # 第一幀、或畫面大小變了
            self.mask, self.prev = np.ones(small.shape, bool), None
            if self.osd is not None:
                sh, sw = small.shape
                x0, y0, x1, y1 = self.osd
                self.mask[max(int(y0 * sh) - 1, 0):int(y1 * sh) + 1, max(int(x0 * sw) - 1, 0):int(x1 * sw) + 1] = False
        same = self.prev is not None and np.array_equal(small[self.mask], self.prev[self.mask])
        self.prev = small
        self.same_since = (self.same_since if self.same_since is not None else t) if same else None
        return self.same_since is not None and t - self.same_since >= self.hold - 1e-6

    def reset(self):
        """換了來源（例如展演剪接點）：不跟之前的幀比。"""
        self.prev, self.same_since = None, None


def small(frame, rect):
    h, w = frame.shape[:2]
    crop = frame[int(rect[1] * h):int(rect[3] * h), int(rect[0] * w):int(rect[2] * w)]
    s = SMALL / max(crop.shape[:2])
    crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(crop, (5, 5), 0)


def edge_motion(prev, cur, band):
    """床位邊緣一圈「在動」的像素比例。先用 phase correlation 估整張小圖的平移（鏡頭晃動）、把前一幀對齊再相減；
    對齊後邊界外推出來的那幾排像素不算。"""
    (dx, dy), _ = cv2.phaseCorrelate(prev.astype(np.float32), cur.astype(np.float32))
    h, w = cur.shape
    aligned = cv2.warpAffine(prev, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    mx, my = int(math.ceil(abs(dx))) + 1, int(math.ceil(abs(dy))) + 1
    valid = np.zeros_like(band)
    valid[my:h - my, mx:w - mx] = True
    return float((cv2.absdiff(cur, aligned) > PIXEL_TH)[band & valid].mean())


def border_mask(shape):
    h, w = shape
    bh, bw = max(1, int(h * BAND)), max(1, int(w * BAND))
    band = np.ones((h, w), bool)
    band[bh:h - bh, bw:w - bw] = False
    return band


def local_diff(img, ref, grid=GRID):
    """跟空床參考的局部色差（2026/11/28 起）：每個像素 BGR 三色差的平均，切成 grid×grid 格，回傳平均最大的那一格。
    全部格子都 < EMPTY_TH 才算像空床；原本用整張床的平均（＝全部像素的平均），一小塊不一樣會被稀釋。"""
    d = np.abs(img.astype(np.float32) - ref).mean(axis=2)
    h, w = d.shape
    ys = np.linspace(0, h, min(grid, h) + 1).astype(int)
    xs = np.linspace(0, w, min(grid, w) + 1).astype(int)
    s = np.add.reduceat(np.add.reduceat(d, ys[:-1], axis=0), xs[:-1], axis=1)
    return float((s / np.outer(np.diff(ys), np.diff(xs))).max())


class EdgeFeatures:
    """逐幀算床位特徵（live_view.py 即時用；crib_context.features() 批次也用這個，兩邊算法一樣）。
    每次 update 給一幀（要是每秒固定幀數取樣的那幾幀），回傳 (邊緣移動比例, 跟空床參考的局部色差或 None)。"""

    def __init__(self, rect, ref_frame=None):
        self.rect = rect
        self.ref = small(ref_frame, rect).astype(np.float32) if ref_frame is not None else None
        self.prev, self.band = None, None

    def update(self, frame):
        img = small(frame, self.rect)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.band = border_mask(gray.shape) if self.band is None else self.band
        motion = edge_motion(self.prev, gray, self.band) if self.prev is not None else 0.0
        diff = local_diff(img, self.ref) if self.ref is not None else None
        self.prev = gray
        return motion, diff

    def reset(self):
        """離線恢復後：下一幀不跟斷線前的幀比移動（見檔頭 Liveness）。"""
        self.prev = None


def read_empty_ref(cap, slot):
    """讀床位的空床參考畫面（安裝時拍的空床照；沒有就回傳 None），讀完把影片倒回開頭。"""
    if slot["empty_ref"] is None:
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, slot["empty_ref"] * 1000)
    ok, frame = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return frame if ok else None
