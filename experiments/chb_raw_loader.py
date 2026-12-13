"""
=============================================================================
NawaCoreset v2 — Pure-NumPy Streaming CHB-MIT Raw EDF Loader & Feature Extractor
=============================================================================
يقرأ هذا الملف بيانات إشارات الدماغ الخام (CHB-MIT Scalp EEG) بصيغة (.edf)
وملفات الملخصات (chbXX-summary.txt) مباشرة إما من:
  1. مجلد محلي مفكوك (مثل: dataset/chb01, dataset/chb02, ...)
  2. أو مباشرة من داخل ملف الأرشيف المضغوط (chb-mit-scalp-eeg-database-1.0.0.zip)
     بالتدفق في الذاكرة (In-Memory Streaming) ملفاً تلو الآخر دون فك الضغط على القرص!

يستخرج 28 ميزة فيزيائية وطيفية متصلة (Continuous Biophysical & Spectral Features)
لكل نافذة زمنية باستخدام حسابات متجهية فائقة السرعة (Vectorized FFT + Hjorth).
=============================================================================
"""

import os
import re
import gc
import zipfile
import numpy as np


FEATURE_NAMES_28 = [
    'mean', 'std', 'max_abs', 'min_val', 'skewness', 'kurtosis',
    'rms', 'zero_crossing_rate', 'peak_to_peak', 'variance',
    'line_length_mean', 'spectral_entropy_mean', 'spectral_entropy_max',
    'hjorth_activity', 'hjorth_mobility', 'hjorth_complexity',
    'power_delta', 'relpower_delta', 'power_theta', 'relpower_theta',
    'power_alpha', 'relpower_alpha', 'power_beta', 'relpower_beta',
    'power_gamma', 'relpower_gamma', 'total_power', 'spatial_channel_spread'
]


def parse_summary_text(summary_text):
    """
    يحلل محتوى ملف chbXX-summary.txt لاستخراج فترات النوبات الصرعية (بالثواني) لكل ملف .edf.
    Returns: dict { 'chb01_03.edf': [(2996.0, 3036.0)], ... }
    """
    seizure_map = {}
    current_file = None
    pending_start = None

    for raw_line in summary_text.splitlines():
        line = raw_line.strip()
        if line.startswith("File Name:"):
            current_file = line.split(":", 1)[1].strip()
            if current_file not in seizure_map:
                seizure_map[current_file] = []
            pending_start = None
        elif current_file is not None:
            m_start = re.match(r"Seizure\s*\d*\s*Start Time:\s*(\d+)\s*seconds", line, re.IGNORECASE)
            if m_start:
                pending_start = float(m_start.group(1))
                continue
            m_end = re.match(r"Seizure\s*\d*\s*End Time:\s*(\d+)\s*seconds", line, re.IGNORECASE)
            if m_end and pending_start is not None:
                seizure_map[current_file].append((pending_start, float(m_end.group(1))))
                pending_start = None

    return seizure_map


def read_edf_bytes(raw_bytes, max_eeg_channels=18):
    """
    قارئ ثنائي نقي وسريع لملفات European Data Format (.edf) باستخدام NumPy فقط.
    يرجع: (signals_uV: np.ndarray [C, N_samples], fs: float)
    """
    if len(raw_bytes) < 256:
        raise ValueError("EDF file too small (< 256 bytes)")

    header_bytes = int(raw_bytes[184:192].decode('ascii', errors='ignore').strip() or 0)
    num_records = int(raw_bytes[236:244].decode('ascii', errors='ignore').strip() or -1)
    record_duration = float(raw_bytes[244:252].decode('ascii', errors='ignore').strip() or 1.0)
    ns = int(raw_bytes[252:256].decode('ascii', errors='ignore').strip() or 0)

    if ns <= 0 or len(raw_bytes) < header_bytes:
        raise ValueError(f"Invalid EDF header: ns={ns}, header_bytes={header_bytes}")

    pos = 256
    labels = [raw_bytes[pos + i * 16: pos + (i + 1) * 16].decode('ascii', errors='ignore').strip() for i in range(ns)]
    pos += 16 * ns
    pos += 80 * ns  # transducer
    pos += 8 * ns   # physical dimension

    phys_min = np.array([float(raw_bytes[pos + i * 8: pos + (i + 1) * 8].decode('ascii', errors='ignore').strip() or -1.0) for i in range(ns)], dtype=np.float32)
    pos += 8 * ns
    phys_max = np.array([float(raw_bytes[pos + i * 8: pos + (i + 1) * 8].decode('ascii', errors='ignore').strip() or 1.0) for i in range(ns)], dtype=np.float32)
    pos += 8 * ns
    dig_min = np.array([float(raw_bytes[pos + i * 8: pos + (i + 1) * 8].decode('ascii', errors='ignore').strip() or -32768.0) for i in range(ns)], dtype=np.float32)
    pos += 8 * ns
    dig_max = np.array([float(raw_bytes[pos + i * 8: pos + (i + 1) * 8].decode('ascii', errors='ignore').strip() or 32767.0) for i in range(ns)], dtype=np.float32)
    pos += 8 * ns
    pos += 80 * ns  # prefiltering

    samps_per_rec = np.array([int(raw_bytes[pos + i * 8: pos + (i + 1) * 8].decode('ascii', errors='ignore').strip() or 0) for i in range(ns)], dtype=np.int32)

    total_samps_per_rec = int(samps_per_rec.sum())
    if total_samps_per_rec <= 0:
        raise ValueError("Zero samples per record in EDF")

    data_bytes = memoryview(raw_bytes)[header_bytes:]
    avail_records = len(data_bytes) // (total_samps_per_rec * 2)
    if num_records <= 0 or num_records > avail_records:
        num_records = avail_records

    raw_int16 = np.frombuffer(data_bytes, dtype='<i2', count=num_records * total_samps_per_rec)
    raw_int16 = raw_int16.reshape(num_records, total_samps_per_rec)

    # اختيار قنوات EEG الصالحة ذات نفس معدل أخذ العينات القياسي (عادة 256 Hz)
    target_spr = int(np.median(samps_per_rec))
    valid_ch = []
    offsets = np.zeros(ns + 1, dtype=np.int32)
    np.cumsum(samps_per_rec, out=offsets[1:])

    for ch in range(ns):
        lbl = labels[ch].upper()
        if samps_per_rec[ch] == target_spr and lbl not in ('-', '', 'ECG', 'EKG', 'VNS'):
            valid_ch.append(ch)
        if len(valid_ch) >= max_eeg_channels:
            break

    if not valid_ch:
        valid_ch = [ch for ch in range(ns) if samps_per_rec[ch] == target_spr][:max_eeg_channels]

    fs = float(target_spr) / max(record_duration, 1e-6)
    n_ch = len(valid_ch)
    signals = np.empty((n_ch, num_records * target_spr), dtype=np.float32)

    for idx_c, ch in enumerate(valid_ch):
        c_start, c_end = offsets[ch], offsets[ch + 1]
        ch_dig = raw_int16[:, c_start:c_end].reshape(-1).astype(np.float32)
        d_range = max(float(dig_max[ch] - dig_min[ch]), 1.0)
        scale = float(phys_max[ch] - phys_min[ch]) / d_range
        offset = float(phys_min[ch]) - float(dig_min[ch]) * scale
        signals[idx_c] = ch_dig * scale + offset

    return signals, fs


def extract_window_features(signals, fs=256.0, window_sec=4.0, seizure_intervals=None, preictal_sec=900.0):
    """
    يقسم الإشارة متعددة القنوات [C, T] إلى نوافذ زمنية بطول window_sec ثوانٍ،
    ويستخرج 28 ميزة فيزيائية وطيفية متصلة لكل نافذة بالتوازي المتجهي.
    التسميات (Labels):
      0 = Inter-ictal (حالة طبيعية)
      1 = Pre-ictal   (حالة ما قبل النوبة خلال 15 دقيقة قبل النوبة)
      2 = Ictal       (حالة النوبة الصرعية الحرجة)
    """
    win_samples = int(round(window_sec * fs))
    n_ch, total_samples = signals.shape
    n_win = total_samples // win_samples
    if n_win == 0:
        return np.empty((0, 28), dtype=np.float32), np.empty((0,), dtype=np.int32)

    # [W, C, S]
    W = signals[:, :n_win * win_samples].reshape(n_ch, n_win, win_samples).transpose(1, 0, 2)
    eps = 1e-7

    # 1. الميزات الزمنية والإحصائية (مع تحويل لوغاريتمي لتثبيت قفزات حركة الأقطاب الكهربائية)
    ch_mean = W.mean(axis=2)                                # [W, C]
    W_centered = W - ch_mean[:, :, None]
    ch_var = np.mean(W_centered ** 2, axis=2) + eps         # [W, C]
    ch_std = np.sqrt(ch_var)

    f_mean = np.clip(ch_mean.mean(axis=1), -500.0, 500.0)
    f_std = np.log1p(ch_std.mean(axis=1))
    f_max_abs = np.log1p(np.max(np.abs(W_centered), axis=(1, 2)))
    f_min = np.log1p(np.abs(np.min(W_centered, axis=(1, 2))))

    norm_W = W_centered / ch_std[:, :, None]
    f_skew = np.clip(np.mean(norm_W ** 3, axis=(1, 2)), -5.0, 5.0)
    f_kurt = np.log1p(np.clip(np.mean(norm_W ** 4, axis=(1, 2)), 0.0, 100.0))

    f_rms = np.log1p(np.sqrt(np.mean(W_centered ** 2, axis=(1, 2)) + eps))
    signs = np.signbit(W_centered)
    zcr = np.mean(signs[:, :, 1:] != signs[:, :, :-1], axis=(1, 2)).astype(np.float32)
    f_ptp = np.log1p(np.mean(np.max(W_centered, axis=2) - np.min(W_centered, axis=2), axis=1))
    f_var = np.log1p(ch_var.mean(axis=1))

    # 2. معاملات Hjorth وطول الخط (Line Length)
    d1 = np.diff(W_centered, axis=2)
    d2 = np.diff(d1, axis=2)
    f_line_length = np.log1p(np.mean(np.abs(d1), axis=(1, 2)))

    var_d1 = np.mean(d1 ** 2, axis=2) + eps
    var_d2 = np.mean(d2 ** 2, axis=2) + eps

    mob = np.sqrt(var_d1 / ch_var)                          # [W, C]
    comp = np. clip(np.sqrt(var_d2 / var_d1) / (mob + eps), 0.0, 20.0)

    f_hjorth_act = f_var
    f_hjorth_mob = mob.mean(axis=1)
    f_hjorth_comp = comp.mean(axis=1)

    # 3. الميزات الطيفية (Vectorized Hanning FFT Band Powers & Spectral Entropy)
    hann = np.hanning(win_samples).astype(np.float32)[None, None, :]
    fft_vals = np.fft.rfft(W_centered * hann, axis=2)
    psd = (np.abs(fft_vals) ** 2) / (win_samples * fs)      # [W, C, F]
    freqs = np.fft.rfftfreq(win_samples, d=1.0 / fs)

    # قناع الترددات المفيدة (0.5 - 48 Hz)
    valid_f = (freqs >= 0.5) & (freqs <= 48.0)
    psd_valid = psd[:, :, valid_f] + eps
    total_psd = np.sum(psd_valid, axis=2)                   # [W, C]

    # الإنتروبيا الطيفية (Spectral Entropy)
    p_norm = psd_valid / total_psd[:, :, None]
    spec_ent_ch = -np.sum(p_norm * np.log2(p_norm + eps), axis=2) / np.log2(psd_valid.shape[2])
    f_spec_ent_mean = spec_ent_ch.mean(axis=1)
    f_spec_ent_max = spec_ent_ch.max(axis=1)

    def band_power(f_lo, f_hi):
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(mask):
            return np.zeros(n_win, dtype=np.float32), np.zeros(n_win, dtype=np.float32)
        bp_ch = np.sum(psd[:, :, mask], axis=2)             # [W, C]
        abs_p = np.log1p(bp_ch.mean(axis=1))
        rel_p = (bp_ch / (total_psd + eps)).mean(axis=1)
        return abs_p, rel_p

    p_delta, rp_delta = band_power(0.5, 4.0)
    p_theta, rp_theta = band_power(4.0, 8.0)
    p_alpha, rp_alpha = band_power(8.0, 13.0)
    p_beta, rp_beta   = band_power(13.0, 30.0)
    p_gamma, rp_gamma = band_power(30.0, 48.0)

    f_total_power = np.log1p(total_psd.mean(axis=1))
    f_spatial_spread = ch_std.std(axis=1) / (f_std + eps)

    X_feat = np.column_stack([
        f_mean, f_std, f_max_abs, f_min, f_skew, f_kurt,
        f_rms, zcr, f_ptp, f_var,
        f_line_length, f_spec_ent_mean, f_spec_ent_max,
        f_hjorth_act, f_hjorth_mob, f_hjorth_comp,
        p_delta, rp_delta, p_theta, rp_theta,
        p_alpha, rp_alpha, p_beta, rp_beta,
        p_gamma, rp_gamma, f_total_power, f_spatial_spread
    ]).astype(np.float32)

    X_feat = np.nan_to_num(X_feat, nan=0.0, posinf=0.0, neginf=0.0)

    # 4. حساب التسمية الزمنية لكل نافذة (0=Normal, 1=Pre-ictal, 2=Seizure)
    y_labels = np.zeros(n_win, dtype=np.int32)
    if seizure_intervals:
        t_starts = np.arange(n_win, dtype=np.float32) * window_sec
        t_ends = t_starts + window_sec
        for (sz_s, sz_e) in seizure_intervals:
            pre_s = max(0.0, sz_s - preictal_sec)
            is_pre = (t_ends > pre_s) & (t_starts < sz_s)
            y_labels[is_pre] = np.maximum(y_labels[is_pre], 1)
            is_ictal = (t_ends > sz_s) & (t_starts < sz_e)
            y_labels[is_ictal] = 2

    return X_feat, y_labels


def load_chb_mit_raw(
    source_path,
    window_sec=4.0,
    max_patients=None,
    max_normal_files_per_patient=4,
    smoke_test=False
):
    """
    يحمّل بيانات CHB-MIT الخام ويستخرج الميزات المتصلة (28-D) إما من:
      - مجلد محلي (مثل D:\\Coding\\Extra_Projects\\NawaCoreset\\dataset)
      - أو ملف ZIP مباشرة (مثل D:\\datasets\\chb-mit-scalp-eeg-database-1.0.0.zip)
    دون فك ضغط الأرشيف على القرص!

    يرجع: X (float32 [N, 28]), y (int32 [N]), patient_ids (int32 [N]), patient_names (list[str])
    """
    if smoke_test:
        max_patients = 1
        max_normal_files_per_patient = 1

    X_list, y_list, pid_list = [], [], []
    patient_names = []

    if os.path.isfile(source_path) and source_path.lower().endswith('.zip'):
        print(f"📦 قراءة متدفقة مباشرة من أرشيف ZIP (بدون فك الضغط على القرص): {source_path}")
        with zipfile.ZipFile(source_path, 'r') as zf:
            all_names = zf.namelist()
            # استكشاف ملفات الملخصات chbXX-summary.txt
            summary_entries = sorted([n for n in all_names if n.endswith('-summary.txt')])
            if max_patients is not None:
                summary_entries = summary_entries[:max_patients]

            for p_idx, sum_entry in enumerate(summary_entries):
                p_dir = os.path.dirname(sum_entry)
                p_name = os.path.basename(p_dir) or f"chb{p_idx+1:02d}"
                patient_names.append(p_name)

                sum_text = zf.read(sum_entry).decode('utf-8', errors='ignore')
                seizure_map = parse_summary_text(sum_text)

                edf_entries = sorted([
                    n for n in all_names
                    if n.startswith(p_dir + '/') and n.lower().endswith('.edf')
                ])
                # إعطاء الأولوية لجميع ملفات النوبات + عدد محدد من الملفات الطبيعية لكل مريض
                seizure_edfs = [e for e in edf_entries if seizure_map.get(os.path.basename(e)) or (e + '.seizures') in all_names]
                normal_edfs = [e for e in edf_entries if e not in seizure_edfs]
                if max_normal_files_per_patient is not None:
                    normal_edfs = normal_edfs[:max_normal_files_per_patient]
                selected_edfs = seizure_edfs[:2 if smoke_test else None] + normal_edfs

                for edf_entry in selected_edfs:
                    bname = os.path.basename(edf_entry)
                    sz_intervals = seizure_map.get(bname, [])
                    try:
                        raw_bytes = zf.read(edf_entry)
                        signals, fs = read_edf_bytes(raw_bytes)
                        del raw_bytes
                        X_f, y_f = extract_window_features(signals, fs=fs, window_sec=window_sec, seizure_intervals=sz_intervals)
                        del signals
                        if len(X_f) > 0:
                            X_list.append(X_f)
                            y_list.append(y_f)
                            pid_list.append(np.full(len(X_f), p_idx, dtype=np.int32))
                    except Exception as e:
                        print(f"   ⚠️ تخطي الملف {bname}: {e}")
                gc.collect()

    elif os.path.isdir(source_path):
        print(f"📂 قراءة ملفات CHB-MIT الخام من المجلد: {source_path}")
        sub_dirs = sorted([
            os.path.join(source_path, d) for d in os.listdir(source_path)
            if os.path.isdir(os.path.join(source_path, d)) and d.lower().startswith('chb')
        ])
        if not sub_dirs:
            sub_dirs = [source_path]
        if max_patients is not None:
            sub_dirs = sub_dirs[:max_patients]

        for p_idx, p_dir in enumerate(sub_dirs):
            p_name = os.path.basename(p_dir)
            patient_names.append(p_name)

            seizure_map = {}
            for fname in os.listdir(p_dir):
                if fname.endswith('-summary.txt'):
                    with open(os.path.join(p_dir, fname), 'r', encoding='utf-8', errors='ignore') as f:
                        seizure_map.update(parse_summary_text(f.read()))

            edf_files = sorted([f for f in os.listdir(p_dir) if f.lower().endswith('.edf')])
            seizure_edfs = [
                f for f in edf_files
                if seizure_map.get(f) or os.path.exists(os.path.join(p_dir, f + '.seizures'))
            ]
            normal_edfs = [f for f in edf_files if f not in seizure_edfs]
            if max_normal_files_per_patient is not None:
                normal_edfs = normal_edfs[:max_normal_files_per_patient]
            selected_edfs = (seizure_edfs[:1] + normal_edfs[:1]) if smoke_test else (seizure_edfs + normal_edfs)

            for bname in selected_edfs:
                edf_path = os.path.join(p_dir, bname)
                sz_intervals = seizure_map.get(bname, [])
                try:
                    with open(edf_path, 'rb') as f:
                        raw_bytes = f.read()
                    signals, fs = read_edf_bytes(raw_bytes)
                    del raw_bytes
                    X_f, y_f = extract_window_features(signals, fs=fs, window_sec=window_sec, seizure_intervals=sz_intervals)
                    del signals
                    if len(X_f) > 0:
                        X_list.append(X_f)
                        y_list.append(y_f)
                        pid_list.append(np.full(len(X_f), p_idx, dtype=np.int32))
                except Exception as e:
                    print(f"   ⚠️ تخطي الملف {bname}: {e}")
            gc.collect()
    else:
        raise FileNotFoundError(f"لم يتم العثور على مسار CHB-MIT: {source_path}")

    if not X_list:
        raise RuntimeError("لم يتم استخراج أي نوافذ من ملفات CHB-MIT!")

    X_all = np.vstack(X_list).astype(np.float32)
    y_all = np.concatenate(y_list).astype(np.int32)
    pids_all = np.concatenate(pid_list).astype(np.int32)
    return X_all, y_all, pids_all, patient_names
