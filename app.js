// Gaze pilot v2 (Run 6): WebGazer + MediaPipe Face Landmarker attention test with a YouTube lecture.
// Run 6 tests eyes and ears separately (slow changes to the picture or the sound) and adds tracker-started probes.
import { QUESTION_BANK } from './questions.js';
const CONFIG = {
  SUPABASE_URL: 'https://jgsvrroksgdllqenhicz.supabase.co', // study build: public URL          // optional, e.g. 'https://abcd1234.supabase.co'
  SUPABASE_ANON_KEY: 'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6Impnc3Zycm9rc2dkbGxxZW5oaWN6Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTExOTU2OTksImV4cCI6MjEwNjc3MTY5OX0.Hm5NE2HzWCPQdSZs-pEctYylSKgdL9Ci_0jFXeAIAhM', // public anon key: row-level security allows INSERT only, no reads     // optional publishable or anon key
  DEFAULT_VIDEO_ID: 'eMlx5fFNoYc', // Run 6b: 3Blue1Brown, "Attention in transformers, step-by-step" (Deep Learning Chapter 6, 26 min)
  SAMPLE_HZ: 10,             // rows recorded per second while watching
  FACE_HZ: 5,                // face analysis rate
  // WebEyeTrack (Davalos et al., 2025) runs next to WebGazer for comparison, in wet.html. It learns from the same
  // calibration clicks as WebGazer: one point per calibration target (it ignores clicks less than 1 s apart).
  WET: { MAX_POINTS: 9, CALIB_ON_CLICK: 3, FRESH_MS: 400 },
  VIDEO_MARGIN: 0.08,        // gaze within 8% of the video edge still counts as "on video"
  // Attention rules (tuned on one pilot run, so re-check them on new data)
  YAW_DEG: 12,               // head turned more than this from your calibration pose = head turned
  PITCH_DEG: 15,             // head tipped up or down by more than this = head tilted
  DOWN_PITCH_DEG: 10,        // head nodded down by more than this = looking down
  EYES_DOWN: 0.55,           // average eye-looking-down score over 1 s above this = looking down
  TALK_STD: 0.03,            // jaw movement (std over 2 s) above this, with a real opening = talking
  TALK_PEAK: 0.10,
  GAZE_OFF_FRAC: 0.7,        // gaze off the video for this share of the last GAZE_OFF_S seconds = eyes off the video
  GAZE_OFF_S: 1.5,           // how long the gaze has to stay off the video
  IGNORE_OFFSCREEN_GAZE: true, // gaze beyond the edges of the screen can't be a look at the video, so it isn't counted as "eyes off"
  // In natural watching, eyes pointing down on their own is usually reading captions, heavy eyelids, or a glance at the keys,
  // not looking away. So only a head nod counts as looking down. Scripted runs (natural watching off) still use the eyes.
  NATURAL_EYES_DOWN: false,
  NOTEPAD_YAW_MAX: 25,       // eyes down with the head turned up to this much = looking down (notepad or phone beside you), not "head turned"
  POSE_SETTLE_S: 30,         // a new head posture held this long is treated as a posture change and becomes the new reference (0 = never)
  // Personal thresholds, set from two short clips at calibration (say a sentence, look down at the notepad).
  // They are kept inside a safe range around the standard values above.
  PERSONAL_THRESHOLDS: true,
  // Looking down is also judged against how far your eyes point down when you look at the screen (the calibration dots).
  // With the laptop on your lap the camera looks up at you, so even looking at the screen reads as "eyes down".
  SCREEN_LEVEL: true,
  // Self-adjusting baseline: instead of one fixed eyes-down cutoff, judge eyes-down and head nod against your own recent level
  // while your head faces the screen. A low laptop camera, or a change in how you sit, then stops counting as looking down.
  // The report shows the score with and without it. Turn off here or with the tick box on the first screen.
  ADAPTIVE_BASELINE: true,
  ADAPT_WINDOW_S: 120,       // eyes-down level = median over the last this many seconds of playing time with the head facing the screen
  ADAPT_PITCH_WINDOW_S: 60,  // head-nod reference = median over the last this many seconds
  ADAPT_MIN_S: 3,            // until this much facing-the-screen data exists, the fixed cutoffs are used
  ADAPT_MARGIN: 0.15,        // eyes-down must rise this far above your own running level to count as looking down
  // Yawns: a full yawn keeps the jaw wide open for a while. A hand over the mouth often leaves only a brief opening,
  // so shorter ones are counted separately as "possible", and checked against the eyes closing or squeezing.
  YAWN_JAW: 0.5,             // jaw-open score for a wide opening
  TALK_MEAN: 0.05,           // talking also needs the jaw to be open this much on average over the 2 s (brief spikes aren't speech)
  YAWN_QUIET_S: 6,           // after a wide jaw opening, don't read the next few seconds as talking (talking never opened the jaw this wide)
  YAWN_FULL_S: 1.2,          // held this long = a full yawn
  YAWN_SHORT_S: 0.3,         // held this long but less = a possible short or covered yawn
  YAWN_BRIEF_S: 0.2,         // an opening this brief (one face frame) counts too, but only if the eyes also close or squeeze
  YAWN_MERGE_S: 4,           // openings closer together than this are one yawn
  YAWN_MARK_MAX_S: 8,        // a yawn mark ends by itself after this long, so it can't be left on by accident
  YAWN_EYE_PCT: 0.9,         // eyes-closed or eyes-squeezed above this share of your own readings counts as the eye check
  YAWN_EYE_WINDOW_S: 1.5,    // looked for this close to the jaw opening
  SCREEN_MARGIN: 0.20,       // the cutoff is at least this far above your eyes-down level at the screen...
  EYES_DOWN_CEIL: 0.95,      // ...but never above this
  REF: { DOWN_FRAC: 0.8, DOWN_MIN: 0.45, DOWN_MAX: 0.65, SPEECH_FRAC: 0.4, TALK_MIN: 0.02, TALK_MAX: 0.045 },
  LM_YAW: 0.18,              // thresholds for the WebGazer-landmark fallback (unitless)
  LM_PITCH: 0.10,
  MIN_EPISODE_S: 2,          // off-task stretches shorter than this are not counted as episodes
  // Zone-out check-ins: "Just before this, where was your mind?" asked a few times during the lecture.
  PROBES: {
    EVERY_S: 150,            // roughly one every 2.5 minutes
    WINDOW_S: 30,            // the app's readings from this many seconds before each check-in are compared with the answer
    CLEAR_S: 40,             // keep at least this far from quick questions and accuracy checks
    MIN_GAP_S: 60,           // and at least this far from the previous check-in
    JITTER_S: 20,            // a little randomness, so check-ins aren't predictable
  },
  // How much each state counts towards the attention score (1 = fully attentive, 0 = not at all).
  // These are judgement calls, not measurements. Change them to see how the score moves.
  // Attention probes: small signals during the lecture that an attentive student notices and answers.
  // A star to the right of the video (glance at it), a beep (glance at the ring to the left of the video),
  // or the video going blurry for a moment (press B). Missing them, or answering late, is the sign of a lapse.
  APROBES: {
    // Run 5: slow-change probes after Kwok et al. (2024, Scientific Reports 14:27955). The sound slowly fades out, or the
    // picture slowly blurs; press S as soon as you notice and it comes straight back. A slow change has no single moment
    // that grabs attention, so how long it takes to notice depends on whether you were following the lecture.
    // (Runs 1-4 used 'star', 'beep', 'blur'; that code is still here and can be switched back on.)
    // Run 6: four slow probes, two per channel, to separate looking from listening (supervisor's direction, Dec 2026).
    //   Ears: 'vfade' (the lecture's sound fades out) and 'atext' (a voice says "press S", softly at first, louder each time).
    //   Eyes: 'sblur' (the picture blurs) and 'vtext' (the words "Press S" slowly appear on the video, in silence).
    // A student looking away but still listening should catch the ear probes and miss the eye probes.
    TYPES: ['vfade', 'sblur', 'vtext', 'atext'],
    EVERY_S: 130,            // scheduled ones: about one every 2 minutes; the rest are triggered (TRIGGER below)
    CHECKIN_EVERY: true,     // Run 6b: every scheduled probe gets a check-in after it (Run 6 paired only 3 of 5)
    JITTER_S: 15,            // a little randomness, so they can't be predicted
    MIN_GAP_S: 50,           // at least this far apart (start to start; each can last up to 30 s)
    CLEAR_S: 15,             // and at least this far from quick questions, accuracy checks and unpaired check-ins
    START_S: 30, END_S: 15,  // none in the first 30 s or the last 15 s (with posture recalibration on: none until 20 s after it)
    PAIR_ALL: true,          // Runs 1 and 2: both mind-wandering reports came at unpaired check-ins, so now every check-in follows a probe
    PAIR_GAP_S: 2,           // a paired check-in comes this long after its probe's answer window, so its answer is about that moment
    STAR_S: 3,               // the star stays this long
    FADE_S: 0.5,             // and fades in over this long (a soft onset needs some watching to notice; a sudden flash grabs everyone)
    STAR_SIZE: 0.05,         // star size as a share of the screen height
    GAZE_WINDOW_S: 3,        // a glance at the star or ring within this long of the onset counts
    BLUR_S: 1.5, BLUR_PX: 4, // the video blurs this long, this strongly
    KEY_WINDOW_S: 4,         // a B press within this long of the blur onset counts
    HIT_RUN: 2,              // this many rows in a row (10 per second) inside the zone count as a look
    ZONE_ERR_X: 1.5,         // look band half-width = 1.5 x the horizontal error left after correction...
    ZONE_MIN: 0.04, ZONE_MAX: 0.15, // ...kept between 4% and 15% of the screen width
    // Run 1 showed WebGazer's vertical estimate shifting by 400-900 px while horizontal held up. So targets differ only
    // left versus right, and star and beep are scored on horizontal position alone.
    MOVE_FRAC: 0.5,          // gaze moved at least half way from where it was towards the target
    // Fixed before the 30-minute run (Run 4), after Run 3: two "looks" came 0.11 s and 0.34 s after onset, faster than
    // anyone can see a target and move their eyes, especially through WebGazer's ~0.4 s delay. Gaze that enters the
    // target's band sooner than this after the onset is treated as passing by chance, not a response; a look then
    // counts only if the gaze leaves the band and comes back after this time.
    MIN_LOOK_MS: 500,
    INSET_X: 0.07, INSET_Y: 0.11, // how far in from the video's corners the star and ring sit (when there are no margins)
    // Run 2: gaze passed through the video's left and right edges 22% of the time just watching, so a glance at a target
    // there couldn't be told from chance. Now the video is narrower and the targets sit in the margins beside it.
    SIDE_MARGIN: 0.12,       // each side margin, as a share of the screen width (the targets sit in the middle of it)
    BEEP_HZ: 1000, BEEP_S: 0.18, BEEP_GAIN: 0.25,
    SLOW: {
      RAMP_S: 20,            // volume falls 100% -> 0% over 20 s (5% a second, as in Kwok et al.); blur 0 -> BLUR_MAX_PX over 20 s
      HOLD_S: 10,            // then stays at its strongest this long; no S press by then counts as missed and it comes back
      BLUR_MAX_PX: 8,
      STEP_MS: 100,          // the change is updated 10 times a second, so it looks continuous
      WARMUP: true,          // after recalibration: 4 announced probes (2 of each) to measure your own reaction time when watching out for them
      WARMUP_N: 8,           // Run 6: 2 of each of the 4 kinds
      WARMUP_GAP_S: [8, 15], // pause before each warm-up probe
      // Fixed before Run 5: a press counts as "late" when it is slower than 1.5 x your warm-up median for that kind, and at
      // least 1 s slower. Kwok et al. used one average reaction time (3.59 s) for everyone; this uses your own.
      LATE_X: 1.5, LATE_MIN_MS: 1000,
      // Run 6: Run 5's straight-line volume fade was barely noticeable for the first several seconds and then sudden near
      // the end (reaction times 1.9-18.9 s, against 3.9-6.2 s for the blur). Loudness follows decibels, not the volume
      // number, so the fade now drops a steady FADE_DB decibels over RAMP_S (each second sounds like the same step down).
      FADE_DB: 40,
      // Run 6: Run 5's warm-up gave unreliable baselines (four probes, some pressed while still settling). "Late" is now judged
      // against your own median for that kind across the whole session; the warm-up baseline is still shown beside it.
      BASELINE: 'session',
      // Run 6: the "Press S" text fades in from invisible to fully visible over RAMP_S, at one of four inner corners of the video.
      TEXT_SIZE: 0.034,      // text height as a share of the screen height
      TEXT_INSET: 0.10,      // how far in from the video's corners
      // Run 6: the spoken "press S" is repeated every SPEAK_EVERY_S, starting very quiet and getting louder over RAMP_S.
      SPEAK_EVERY_S: 3.5, SPEAK_MIN_VOL: 0.08, SPEAK_TEXT: 'press S',
    },
    // Run 6: triggered probes (supervisor's direction: probe when the system thinks you have zoned out).
    // When the tracker reads you as off the video for HOLD_S in a row, a probe starts right away, followed by a check-in.
    // Scheduled ones are spread at random as before. Comparing the two shows whether the tracker's "off" moments really
    // are zone-outs (triggered check-ins should say "elsewhere" more often), and the scheduled ones catch the zone-outs it misses.
    TRIGGER: {
      ON: false,             // Run 7b (classmates): off. In Run 7 gaze rarely read "off" during mind-wandering (eyes stayed on the
                             // screen), so it never fired. Turn back on once a better trigger signal is chosen from several people's data.
      OFF_STATES: ['gaze_off', 'looking_down', 'head_turned', 'head_tilted'],
      HOLD_S: 4,             // off the video this long in a row (Run 6b: 6 s never fired; the longest "off" stretch in Run 6 was 5.4 s)
      MIN_GAP_S: 60,         // at least this long after any probe or check-in ended
      CLEAR_AHEAD_S: 40,     // and not this close before a scheduled probe, check-in, question or accuracy check
      MAX_PER_SCHEDULED: 0.5, // at most half as many triggered probes as scheduled ones, to keep interruptions bearable
    },
  },
  // Runs 1 and 2: the head tilted about 8-11 degrees further down while watching than during calibration, and WebGazer
  // read that as gaze several hundred pixels lower. So after the first minute the lecture pauses for a short click
  // calibration in the posture you are actually watching in, followed by a full accuracy check.
  RECAL: { AT_S: 60, CLICKS: 3 },
  FINAL_CHECK: true,
  // Tracker test (no lecture): calibrate once sitting upright, then 9 dots in each sitting position, with both trackers.
  // It measures how each tracker's estimate shifts as the head tilts, leans and turns, which is what broke Runs 1-3.
  TTEST: {
    GRID: [15, 50, 85],      // dot positions, % of the screen, in both directions (3 x 3)
    SETTLE_MS: 900,          // time to move the eyes to a dot before measuring
    COLLECT_MS: 1500,        // measuring time per dot
    FACE_HZ: 2,              // face analysis only to measure head angle and distance, so it runs lightly
    POSTURES: [
      { key: 'upright', label: 'Upright', title: 'Sit upright', text: 'Sit exactly as you did during calibration.' },
      { key: 'watching', label: 'Watching', title: 'Your usual watching posture', text: 'Settle the way you normally sit through a lecture: relaxed, head a little lower. Keep your eyes on the screen.' },
      { key: 'head_low', label: 'Head lower', title: 'Head lower still', text: 'Lower your head further, as if you were slumping late in a long lecture. Keep looking at the screen with your eyes.' },
      { key: 'lean_back', label: 'Lean back', title: 'Lean back', text: "Lean back in your chair, about a hand's width further from the screen than at the start. Keep your head roughly level." },
      { key: 'lean_in', label: 'Lean in', title: 'Lean in', text: "Lean in, about a hand's width closer to the screen than at the start. Keep your head roughly level." },
      { key: 'turned', label: 'Turned', title: 'Head turned a little', text: 'Turn your head slightly to the left, about as far as you would to glance at a notebook beside the laptop. Look at the dots with your eyes.' },
      { key: 'upright_again', label: 'Upright again', title: 'Upright again', text: 'Sit upright exactly as at the start. Comparing this with the first position shows what changed just with time.' },
    ],
  },         // one more accuracy check when the lecture ends, so you have start, middle and end
  WEIGHTS: { focused: 1, gaze_off: 0.5, looking_down: 0.5, talking: 0.5, no_gaze: 0.5, head_turned: 0, head_tilted: 0, no_face: 0 },
  LEVELS: [[80, 'High'], [60, 'Moderate'], [0, 'Low']],
};
const MP_VERSION = '1.0.1';
const WG_FACEMESH = 'https://cdn.jsdelivr.net/npm/webgazer@3.5.3/dist/mediapipe/face_mesh';

const MARKS = [
  { key: 'l', id: 'looking_left', name: 'Looking left' },
  { key: 'r', id: 'looking_right', name: 'Looking right' },
  { key: 'n', id: 'writing_notes', name: 'Writing notes' },
  { key: 'p', id: 'phone', name: 'Phone' },
  { key: 'a', id: 'away', name: 'Away from desk' },
  { key: 't', id: 'talking', name: 'Talking' },
  { key: 'y', id: 'yawn', name: 'Yawning' },
  { key: 'o', id: 'other', name: 'Other' },
];
const LABEL_NAMES = Object.fromEntries(MARKS.map((m) => [m.id, m.name]));
const STATES = {
  focused:      { name: 'Focused on video',        color: '#7FB083' },
  looking_down: { name: 'Looking down',            color: '#E69F00' },
  talking:      { name: 'Talking',                 color: '#0072B2' },
  head_turned:  { name: 'Head turned sideways',    color: '#D55E00' },
  head_tilted:  { name: 'Head tipped up or down',  color: '#CC79A7' },
  gaze_off:     { name: 'Eyes off the video',      color: '#E5D23C' },
  no_gaze:      { name: 'Face seen, no gaze',      color: '#B8BEBA' },
  no_face:      { name: 'No face in camera',       color: '#555B58' },
};
const STEP_OF = { setup: 0, position: 1, calibrate: 2, validate: 2, reference: 2, result: 2, watch: 3, ttest: 3, report: 4 };

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const r3 = (n) => (n == null || Number.isNaN(n) ? null : Math.round(n * 1000) / 1000);
const r1 = (n) => (n == null || Number.isNaN(n) ? null : Math.round(n * 10) / 10);
const deg = (rad) => (rad * 180) / Math.PI;
const angDiff = (a, b) => { let d = a - b; while (d > 180) d -= 360; while (d < -180) d += 360; return d; };
const median = (a) => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const mean = (a) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);
const fmtTime = (s) => { s = Math.max(0, Math.round(s || 0)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; };
const pct = (x) => (x == null ? 'n/a' : `${Math.round(x * 100)}%`);
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------------- state ----------------
const S = {
  phase: 'setup', sessionId: null, participant: '', device: '', mode: 'lecture', faceHz: null, ttest: null, collectingWet: null,
  driftMin: 2, darkCal: false, faceOn: true, recOn: false,
  gaze: { x: null, y: null, t: 0 }, lm: { yaw: null, pitch: null, t: 0 },
  face: { present: false, t: 0 },
  faceFrame: null, mpReady: false, mpError: null, bsNames: null,
  wet: { x: null, y: null, open: false, t: 0 }, wetOn: true, wetReady: false, wetError: null, wetFrame: null, wetN: 0, wetFirst: 0, wetMs: [], wetCalibSent: 0, recalOn: true, recalDone: false,
  collecting: null, baseline: null, labels: new Set(), videoRect: null,
  poseRun: null, poseChanges: [], ref: null, refSkip: false, winFrom: 0, nextCheckAt: Infinity, inCheck: false, inQuestion: false, askQ: true, qs: [], qNext: 0, qResults: [], askP: true, probes: [], pNext: 0, pResults: [], natural: true, adaptive: CONFIG.ADAPTIVE_BASELINE, adaptRows: [], altStates: new Map(), lastAlt: null, selfCatches: [], askA: true, aprobes: [], aNext: 0, aResults: [], aPractice: [], inAProbe: false, inPractice: false, aCollect: null, gazeBuf: [], blurOpen: null, slowOpen: null, inWarmup: false, warmAt: null, warmDone: true, audio: null, zRec: null, zTimer: null, autoPause: false, liveOn: false, lastVt: 0,
  timers: [], finished: false, started: false,
  log: { session: null, samples: [], events: [], checks: [], summary: null },
};

// ---------------- YouTube player ----------------
let ytPromise = null;
function loadYT() {
  if (ytPromise) return ytPromise;
  ytPromise = new Promise((resolve, reject) => {
    if (window.YT && window.YT.Player) { resolve(); return; }
    const prev = window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady = () => { if (prev) prev(); resolve(); };
    const s = document.createElement('script');
    s.src = 'https://www.youtube.com/iframe_api';
    s.onerror = () => { ytPromise = null; reject(new Error('Could not reach YouTube. Check your internet connection.')); };
    document.head.appendChild(s);
  });
  return ytPromise;
}

const YT_ERRORS = {
  2: "That doesn't look like a valid YouTube video.",
  5: 'YouTube could not play this video in the browser. Try another one.',
  100: 'That video was removed or is private.',
  101: "The owner doesn't allow this video to be embedded. Try another one.",
  150: "The owner doesn't allow this video to be embedded. Try another one.",
  153: 'YouTube blocked the video. Open this page from a local server (npx serve) or a website, not by double-clicking the file.',
};

const M = {
  player: null, ready: false, duration: null, title: '', videoId: null, state: -1, error: null,
  time() { try { return this.player.getCurrentTime() || 0; } catch { return 0; } },
  playing() { return this.state === 1; },
  play() { try { this.player.playVideo(); } catch { /* ignore */ } },
  pause() { try { this.player.pauseVideo(); } catch { /* ignore */ } },
  volume() { try { return this.player.getVolume(); } catch { return null; } },
  muted() { try { return this.player.isMuted(); } catch { return null; } },
  unmute() { try { this.player.unMute(); } catch { /* ignore */ } },
  setVolume(v) { try { this.player.setVolume(Math.max(0, Math.min(100, Math.round(v)))); } catch { /* ignore */ } },
  async load(id) {
    await loadYT();
    if (this.player) { try { this.player.destroy(); } catch { /* ignore */ } this.player = null; }
    $('yt-host').innerHTML = '<div id="yt"></div>';
    Object.assign(this, { ready: false, error: null, duration: null, title: '', state: -1, videoId: id });
    return new Promise((resolve) => {
      const timer = setTimeout(() => resolve({ ok: false, msg: 'The video took too long to load. Check your connection, or try another video.' }), 20000);
      const done = (v) => { clearTimeout(timer); resolve(v); };
      this.player = new window.YT.Player('yt', {
        videoId: id, width: '100%', height: '100%',
        playerVars: { controls: 0, disablekb: 1, rel: 0, modestbranding: 1, playsinline: 1, fs: 0, iv_load_policy: 3 },
        events: {
          onReady: async (e) => {
            try { e.target.unloadModule('captions'); } catch { /* not every video supports it */ }
            let d = 0;
            for (let i = 0; i < 25 && !(d > 0); i++) { d = e.target.getDuration(); if (!(d > 0)) await sleep(150); }
            this.ready = true; this.duration = d > 0 ? d : null;
            try { this.title = (e.target.getVideoData() || {}).title || ''; } catch { /* ignore */ }
            done({ ok: true });
          },
          onStateChange: (e) => { this.state = e.data; onMediaState(e.data); },
          onError: (e) => { this.error = e.data; done({ ok: false, code: e.data }); },
        },
      });
    });
  },
};

function ytId(input) {
  const s = (input || '').trim();
  if (/^[\w-]{11}$/.test(s)) return s;
  try {
    const u = new URL(s);
    if (u.hostname.includes('youtu.be')) return u.pathname.slice(1, 12);
    const v = u.searchParams.get('v'); if (v) return v.slice(0, 11);
    const m = u.pathname.match(/\/(embed|shorts|live)\/([\w-]{11})/); if (m) return m[2];
  } catch { /* not a URL */ }
  return null;
}

// The lecture needs a loaded video; the tracker test doesn't.
function syncStart() {
  $('start').disabled = S.mode !== 'tracker' && $('vid-card').dataset.state !== 'ready';
}

async function chooseVideo(id) {
  const card = $('vid-card');
  card.dataset.state = 'loading';
  syncStart();
  $('vid-title').textContent = 'Loading the lecture…';
  $('vid-sub').textContent = ''; $('vid-msg').textContent = '';
  const img = $('vid-thumb'); img.hidden = false; img.src = `https://i.ytimg.com/vi/${id}/mqdefault.jpg`;
  let res;
  try { res = await M.load(id); } catch (e) { res = { ok: false, msg: e.message }; }
  if (!res.ok) {
    card.dataset.state = 'error';
    img.hidden = true;
    $('vid-title').textContent = "This video can't be used";
    $('vid-msg').textContent = res.msg || YT_ERRORS[res.code] || 'YouTube returned an error. Try another video.';
    return;
  }
  card.dataset.state = 'ready';
  $('vid-title').textContent = M.title || `YouTube video ${id}`;
  $('vid-sub').textContent = M.duration ? `${fmtTime(M.duration)} long` : 'Length unknown';
  $('vid-msg').textContent = M.duration && M.duration > 14 * 60 ? 'This is longer than 10 minutes. Fine for the full test, long for a first run.' : '';
  syncStart();
  showQuestionStatus();
}

// Which questions this video gets. A video with an entry in questions.js gets graded questions.
// Any other video gets a few self-rating prompts, which can't be graded without knowing the content.
function questionPlan(id, duration) {
  const bank = QUESTION_BANK[id];
  if (bank) {
    const items = bank.questions.filter((q) => !duration || q.t < duration - 15).map((q, i) => ({ ...q, id: `q${i + 1}`, kind: 'mcq' }));
    return { graded: true, items };
  }
  const d = duration || 0;
  const items = d >= 120 ? [0.25, 0.5, 0.75].map((f, i) => ({ id: `r${i + 1}`, kind: 'rating', t: Math.round(d * f), q: 'How well did you follow the last part of the video?' })) : [];
  return { graded: false, items };
}

function showQuestionStatus() {
  const plan = questionPlan(M.videoId, M.duration);
  $('vid-q').textContent = plan.graded
    ? `${plan.items.length} quick questions are ready for this video and will be graded automatically.`
    : `No question set for this video yet, so you'll get ${plan.items.length} quick self-rating prompts instead (not graded). Add the video to questions.js for graded questions.`;
}

// ---------------- storage (optional database) ----------------
const TABLES = ['events', 'calibration_checks', 'samples', 'session_summaries'];
const up = {
  client: null, enabled: false, busy: false, lastError: null,
  q: Object.fromEntries(TABLES.map((t) => [t, []])),
  sent: Object.fromEntries(TABLES.map((t) => [t, 0])),
  queued: Object.fromEntries(TABLES.map((t) => [t, 0])),
  connect(url, key) {
    this.client = null;
    if (!url || !key || !window.supabase) return false;
    this.client = window.supabase.createClient(url, key, { auth: { persistSession: false } });
    return true;
  },
  async test() {
    if (!this.client) return 'No database settings yet.';
    const { error } = await this.client.from('sessions').select('id', { head: true, count: 'exact' }).limit(1);
    return error ? error.message : null;
  },
  noWet: false, // set when the database has no wet_ columns yet; WebEyeTrack's samples then stay on this device only
  push(table, row) { if (!this.enabled) return; this.q[table].push(table === 'samples' && this.noWet ? stripWet(row) : row); this.queued[table]++; },
  pending() { return TABLES.reduce((n, t) => n + this.q[t].length, 0); },
  async flush() {
    if (!this.enabled || this.busy) return;
    this.busy = true;
    try {
      for (const t of TABLES) {
        while (this.q[t].length) {
          const batch = this.q[t].slice(0, 500);
          const { error } = await this.client.from(t).insert(batch);
          if (error && t === 'samples' && !this.noWet && /wet_/.test(error.message || '')) {
            // schema-update.sql hasn't been run: keep saving everything else, and keep WebEyeTrack's numbers in the download
            this.noWet = true; this.q.samples = this.q.samples.map(stripWet);
            logEvent('webeyetrack', 'not_saved_to_database', { reason: error.message });
            toast("Your database doesn't have WebEyeTrack's columns yet, so its gaze is kept only in the download. Run schema-update.sql to save it.");
            continue;
          }
          if (error) { this.lastError = `${t}: ${error.message}`; return; }
          this.q[t].splice(0, batch.length); this.sent[t] += batch.length; this.lastError = null;
        }
      }
    } catch (e) { this.lastError = e.message || String(e); } finally { this.busy = false; renderSave(); }
  },
};

function stripWet(r) { const { wet_x, wet_y, wet_open, ...rest } = r; return rest; }

function storedSettings() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem('gazepilot.sb') || '{}'); } catch { /* ignore */ }
  return { url: CONFIG.SUPABASE_URL || saved.url || '', key: CONFIG.SUPABASE_ANON_KEY || saved.key || '' };
}

async function refreshStoreStatus() {
  const box = $('store-status'), text = $('store-text');
  const url = $('sb-url').value.trim(), key = $('sb-key').value.trim();
  box.className = 'status';
  if (!url || !key) {
    up.enabled = false;
    text.textContent = 'On this device only. At the end you can download everything as JSON and CSV. No database needed for this first run.';
    return;
  }
  text.textContent = 'Checking the database…';
  up.connect(url, key);
  const err = await up.test();
  if (err) {
    up.enabled = false; box.className = 'status bad';
    text.textContent = `Can't reach the database: ${err}. Check the URL and key, and that you ran schema.sql.`;
  } else {
    up.enabled = true; box.className = 'status ok';
    text.textContent = 'Saving to your Supabase database as you watch, plus a download copy at the end.';
    try { localStorage.setItem('gazepilot.sb', JSON.stringify({ url, key })); } catch { /* ignore */ }
  }
}

// ---------------- logging ----------------
function logEvent(type, label = null, detail = null) {
  const row = { session_id: S.sessionId, t_ms: Date.now(), video_t: M.ready ? r3(M.time()) : null, type, label, detail };
  S.log.events.push(row);
  up.push('events', row);
}

function setPhase(p) {
  S.phase = p; document.body.dataset.phase = p;
  const step = STEP_OF[p] ?? 0;
  document.querySelectorAll('#steps li').forEach((li) => {
    const i = Number(li.dataset.i);
    li.className = i === step ? 'on' : i < step ? 'done' : '';
  });
  window.scrollTo(0, 0);
}

let toastTimer = null;
function toast(msg, ms = 7000) {
  const t = $('toast'); t.textContent = msg; t.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), ms);
}

// ---------------- setup screen ----------------
function initSetup() {
  const s = storedSettings();
  $('sb-url').value = s.url; $('sb-key').value = s.key;
  if (s.url && s.key) $('store-details').open = true;
  refreshStoreStatus();
  $('sb-test').onclick = refreshStoreStatus;
  $('sb-url').onchange = refreshStoreStatus;
  $('sb-key').onchange = refreshStoreStatus;
  try { $('participant').value = localStorage.getItem('gazepilot.name') || ''; $('device').value = localStorage.getItem('gazepilot.device') || ''; } catch { /* ignore */ }

  $('vid-change').onclick = () => { $('vid-custom').hidden = !$('vid-custom').hidden; if (!$('vid-custom').hidden) $('vid-url').focus(); };
  $('vid-load').onclick = () => {
    const id = ytId($('vid-url').value);
    if (!id) { $('vid-msg').textContent = "That doesn't look like a YouTube link. Paste the address of the video."; return; }
    chooseVideo(id);
  };
  $('vid-url').onkeydown = (e) => { if (e.key === 'Enter') $('vid-load').click(); };
  $('start').onclick = startSession;
  document.querySelectorAll('input[name=mode]').forEach((r) => {
    r.onchange = () => {
      S.mode = document.querySelector('input[name=mode]:checked').value;
      const t = S.mode === 'tracker';
      $('sec-lecture').hidden = t; $('sec-options').hidden = t; $('sec-tracker').hidden = !t;
      syncStart();
    };
  });
  chooseVideo(CONFIG.DEFAULT_VIDEO_ID);
}

async function startSession() {
  const err = $('setup-err'); err.textContent = '';
  S.participant = $('participant').value.trim();
  S.device = $('device').value.trim() || 'unnamed device';
  if (!S.participant) { err.textContent = 'Enter your name first.'; $('participant').focus(); return; }
  const tracker = S.mode === 'tracker';
  if (!tracker && (!M.ready || M.error)) { err.textContent = 'Choose a lecture that has finished loading.'; return; }
  try { localStorage.setItem('gazepilot.name', S.participant); localStorage.setItem('gazepilot.device', S.device); } catch { /* ignore */ }
  S.driftMin = Number($('drift').value);
  S.darkCal = !!($('darkcal') && $('darkcal').checked);
  document.body.classList.toggle('darkcal', S.darkCal); // calibration and accuracy checks on the same dark background as the lecture screen
  S.faceOn = $('faceon').value === '1';
  S.recOn = false; // study build: webcam recording removed
  S.askP = $('askp').checked;
  S.natural = $('natural').checked;
  S.adaptive = $('adaptive') ? $('adaptive').checked : CONFIG.ADAPTIVE_BASELINE;
  S.askQ = $('askq').checked;
  S.askA = $('aprobes') ? $('aprobes').checked : true;
  S.wetOn = $('weton') ? $('weton').checked : true;
  S.recalOn = $('recal') ? $('recal').checked : true;
  if (tracker) { // both trackers, light face analysis for head angle, none of the lecture features
    Object.assign(S, { wetOn: true, faceOn: true, faceHz: CONFIG.TTEST.FACE_HZ, recOn: false, askP: false, askQ: false, askA: false, recalOn: false, driftMin: 0 });
  }
  const btn = $('start'); btn.disabled = true; btn.textContent = 'Starting camera…';
  const reset = () => { btn.disabled = false; btn.textContent = 'Turn on camera'; };

  S.sessionId = crypto.randomUUID();
  S.log.session = {
    id: S.sessionId, participant: S.participant, device: S.device, started_at: new Date().toISOString(),
    user_agent: navigator.userAgent,
    screen_w: window.screen.width, screen_h: window.screen.height,
    viewport_w: window.innerWidth, viewport_h: window.innerHeight, dpr: window.devicePixelRatio,
    video_name: tracker ? 'tracker test (no lecture)' : `youtube:${M.videoId}${M.title ? ` ${M.title}` : ''}`, video_duration: tracker ? null : r3(M.duration),
    config: { ...CONFIG, mode: S.mode, SUPABASE_ANON_KEY: undefined, SUPABASE_URL: undefined, drift_min: S.driftMin, dark_calibration: S.darkCal, attention_probes: S.askA, posture_recalibration: S.recalOn ? CONFIG.RECAL : null, webeyetrack: S.wetOn, webeyetrack_points: CONFIG.WET.MAX_POINTS, face_analysis: S.faceOn, record_webcam: S.recOn, webgazer: '3.5.3', mediapipe: MP_VERSION },
  };

  if (up.enabled) {
    const { error } = await up.client.from('sessions').insert(S.log.session);
    if (error) { err.textContent = `Couldn't create the session in the database (${error.message}). Fix the settings, or clear them to save on this device only.`; reset(); return; }
  }
  try { await startWebGazer(); } catch (e) {
    err.textContent = `The camera didn't start: ${e.message || e}. Allow camera access, and open the page over https or localhost.`;
    reset(); return;
  }
  S.started = true;
  logEvent('session_start', null, { participant: S.participant, device: S.device });
  S.timers.push(setInterval(() => up.flush(), 3000));
  S.timers.push(setInterval(updateLive, 200));
  document.addEventListener('fullscreenchange', onFullscreen);
  window.addEventListener('resize', () => { layoutWatch(); if (S.phase === 'watch') setTimeout(logLayout, 250); });
  setPhase('position');
  webgazer.showVideoPreview(true);
  if (tracker) {
    const st = document.querySelector('#steps li[data-i="3"] span'); if (st) st.textContent = 'Test';
    $('pos-text').textContent = 'Sit upright, with light on your face. Move until the box around your eyes turns green, then keep your chair and screen where they are. You will calibrate sitting upright.';
    $('to-calibrate').disabled = true; // WebEyeTrack has to be running before calibration, or it misses the calibration points
  }
  if (S.faceOn) initFace(); else $('face-engine').textContent = 'Head pose will come from WebGazer landmarks. Expressions are off.';
  if (S.wetOn) initWet();
}

// ---------------- WebGazer ----------------
async function startWebGazer() {
  webgazer.params.faceMeshSolutionPath = WG_FACEMESH;
  webgazer.params.videoViewerWidth = 400;
  webgazer.params.videoViewerHeight = 300;
  webgazer.saveDataAcrossSessions(false);
  webgazer.setRegression('ridge');
  webgazer.applyKalmanFilter(true);
  webgazer.setGazeListener(onGaze);
  await webgazer.begin();
  webgazer.removeMouseEventListeners(); // only deliberate calibration clicks train the model
  await webgazer.clearData();
  webgazer.showPredictionPoints(false);
}

function onGaze(data) {
  const now = Date.now();
  S.gaze = data && data.x != null ? { x: data.x, y: data.y, t: now } : { x: null, y: null, t: now };
  if (data && data.eyeFeatures) {
    const pose = lmPose(webgazer.getTracker().getPositions());
    if (pose) S.lm = { ...pose, t: now };
  }
  if (S.gaze.x != null) {
    const g = [now, Math.round(S.gaze.x), Math.round(S.gaze.y)];
    S.gazeBuf.push(g); while (S.gazeBuf.length && now - S.gazeBuf[0][0] > 1000) S.gazeBuf.shift();
    if (S.aCollect) S.aCollect.push(g);
  }
  const wv = wetNow(now);
  if (S.collecting) S.collecting.push({ wx: wv ? wv.x : null, wy: wv ? wv.y : null, x: S.gaze.x, y: S.gaze.y, t: now, lm_yaw: S.lm.yaw, lm_pitch: S.lm.pitch, yaw: S.face.yaw, pitch: S.face.pitch, roll: S.face.roll, eld: S.face.eye_look_down, face_dist: S.face.face_dist });
}

function lmPose(p) {
  if (!p || p.length < 400) return null;
  const nose = p[1], le = p[263], re = p[33], chin = p[152], fore = p[10];
  const mx = (le[0] + re[0]) / 2, my = (le[1] + re[1]) / 2;
  const eyeD = Math.hypot(le[0] - re[0], le[1] - re[1]);
  const faceH = Math.hypot(chin[0] - fore[0], chin[1] - fore[1]);
  if (!eyeD || !faceH) return null;
  return { yaw: r3((nose[0] - mx) / eyeD), pitch: r3((nose[1] - my) / faceH) };
}

// ---------------- face analysis (MediaPipe, in its own hidden page) ----------------
// MediaPipe and WebGazer's bundled face mesh both define a global "Module", so they can't share a page.
// face.html runs MediaPipe on its own and sends results here as messages.
function initFace() {
  $('face-engine').textContent = 'Loading face analysis…';
  const f = document.createElement('iframe');
  f.src = `./face.html?hz=${S.faceHz || CONFIG.FACE_HZ}`;
  f.allow = 'camera';
  f.tabIndex = -1;
  f.setAttribute('aria-hidden', 'true');
  Object.assign(f.style, { position: 'fixed', left: '0', top: '0', width: '2px', height: '2px', opacity: '0', pointerEvents: 'none', border: '0' });
  S.faceFrame = f;
  const fail = (msg) => {
    S.mpReady = false; S.mpError = msg;
    $('face-engine').textContent = "Face analysis didn't load, so head pose will come from WebGazer landmarks only.";
    logEvent('face_analysis', null, { ready: false, error: msg });
  };
  const timer = setTimeout(() => { if (!S.mpReady) fail('Face analysis took too long to start.'); }, 30000);
  window.addEventListener('message', (e) => {
    if (e.source !== f.contentWindow || e.origin !== location.origin) return;
    const m = e.data || {};
    if (m.type === 'face-ready') {
      clearTimeout(timer);
      S.mpReady = true; S.mpError = null;
      $('face-engine').textContent = 'Face analysis ready: head pose, frown, blinks and yawns.';
      logEvent('face_analysis', null, { ready: true });
    } else if (m.type === 'face-error') {
      clearTimeout(timer); fail(m.error || 'unknown error');
    } else if (m.type === 'face') {
      if (m.names && !S.bsNames) { S.bsNames = m.names; logEvent('meta', 'blendshape_names', { names: m.names }); }
      S.face = m.face ? { present: true, t: Date.now(), ...m.face } : { present: false, t: Date.now() };
    }
  });
  document.body.appendChild(f);
}

// ---------------- WebEyeTrack (comparison tracker, in its own hidden page) ----------------
// wet.html runs WebEyeTrack and sends its gaze here as messages. Nothing but gaze numbers leaves that page.
function initWet() {
  const note = $('wet-engine'); if (note) note.textContent = 'Loading WebEyeTrack…';
  const f = document.createElement('iframe');
  f.src = `./wet.html?points=${CONFIG.WET.MAX_POINTS}`;
  f.allow = 'camera';
  f.tabIndex = -1;
  f.setAttribute('aria-hidden', 'true');
  Object.assign(f.style, { position: 'fixed', left: '2px', top: '0', width: '2px', height: '2px', opacity: '0', pointerEvents: 'none', border: '0' });
  S.wetFrame = f;
  const fail = (msg) => {
    if (S.wetReady) { logEvent('webeyetrack', null, { ready: true, error: msg }); return; } // a late warning; keep running
    S.wetReady = false; S.wetError = msg;
    if (note) note.textContent = S.mode === 'tracker'
      ? `WebEyeTrack didn't start (${msg}), so the tracker test can't run. Reload the page to try again.`
      : "WebEyeTrack didn't start, so this session uses WebGazer only.";
    logEvent('webeyetrack', null, { ready: false, error: msg });
  };
  const timer = setTimeout(() => { if (!S.wetReady) fail('WebEyeTrack took too long to start.'); }, 60000);
  window.addEventListener('message', (e) => {
    if (e.source !== f.contentWindow || e.origin !== location.origin) return;
    const m = e.data || {};
    if (m.type === 'wet-ready') {
      clearTimeout(timer);
      S.wetReady = true; S.wetError = null; S.wetFirst = Date.now();
      if (note) note.textContent = 'WebEyeTrack ready. It runs next to WebGazer and learns from the same calibration clicks.';
      logEvent('webeyetrack', null, { ready: true, max_points: m.maxPoints });
      if (S.mode === 'tracker' && S.phase === 'position') $('to-calibrate').disabled = false;
    } else if (m.type === 'wet-error') {
      clearTimeout(timer); fail(m.error || 'unknown error');
    } else if (m.type === 'wet') {
      const now = Date.now();
      S.wetN++;
      if (m.ms != null) { S.wetMs.push(m.ms); if (S.wetMs.length > 600) S.wetMs.shift(); }
      const W = window.innerWidth, H = window.innerHeight;
      S.wet = m.open && m.nx != null ? { x: (m.nx + 0.5) * W, y: (m.ny + 0.5) * H, open: true, t: now } : { x: null, y: null, open: false, t: now };
      if (S.collectingWet) S.collectingWet.push({ x: S.wet.x, y: S.wet.y, t: now, head: m.head || null }); // its own estimates, at its own rate
    }
  });
  document.body.appendChild(f);
}

// One calibration point for WebEyeTrack, at page position (x, y).
function wetCalib(x, y, why = 'calibration') {
  if (!S.wetOn || !S.wetReady || !S.wetFrame || !S.wetFrame.contentWindow) return;
  const nx = x / window.innerWidth - 0.5, ny = y / window.innerHeight - 0.5;
  S.wetFrame.contentWindow.postMessage({ type: 'wet-calib', nx, ny }, location.origin);
  S.wetCalibSent++;
  logEvent('wet_calib', why, { x: Math.round(x), y: Math.round(y) });
}

function wetNow(now = Date.now()) {
  return S.wetOn && S.wetReady && now - S.wet.t < CONFIG.WET.FRESH_MS && S.wet.x != null ? S.wet : null;
}

// ---------------- full screen ----------------
async function enterFullscreen() {
  if (document.fullscreenElement) return;
  try { await document.documentElement.requestFullscreen(); await sleep(350); } catch { /* not fatal */ }
}

function onFullscreen() {
  const on = !!document.fullscreenElement;
  if (S.sessionId) logEvent('fullscreen', null, { on });
  if (!on && !S.finished && ['calibrate', 'validate', 'result', 'watch'].includes(S.phase)) {
    toast('Full screen ended. You calibrated in full screen, so accuracy will drop. Press F to go back, or calibrate again.');
  }
  setTimeout(layoutWatch, 250);
}

// ---------------- calibration ----------------
const CAL_POS = [8, 50, 92];

async function beginCalibration() {
  await enterFullscreen();
  startCalibration();
}

function startCalibration() {
  setPhase('calibrate');
  webgazer.showVideoPreview(false);
  webgazer.showPredictionPoints(false);
  const wrap = $('cal-points'); wrap.innerHTML = '';
  const pts = []; CAL_POS.forEach((y) => CAL_POS.forEach((x) => pts.push([x, y])));
  const order = [0, 1, 2, 5, 4, 3, 6, 7, 8]; // snake through the grid
  const els = [];
  let done = 0, nextIdx = 0;
  const markNext = () => { els.forEach((e) => e.classList.remove('next')); const e = els[order[nextIdx]]; if (e) e.classList.add('next'); };
  pts.forEach(([x, y], i) => {
    const b = document.createElement('button');
    b.className = 'target'; b.type = 'button';
    b.style.left = `${x}%`; b.style.top = `${y}%`;
    b.setAttribute('aria-label', `Calibration point, ${x}% across and ${y}% down`);
    b.innerHTML = '<span class="fill"></span>';
    let clicks = 0;
    b.onclick = () => {
      const r = b.getBoundingClientRect();
      webgazer.recordScreenPosition(r.left + r.width / 2, r.top + r.height / 2, 'click');
      clicks++;
      if (clicks === CONFIG.WET.CALIB_ON_CLICK) wetCalib(r.left + r.width / 2, r.top + r.height / 2);
      b.querySelector('.fill').style.transform = `scale(${clicks / 5})`;
      if (clicks >= 5) {
        b.classList.add('done'); done++;
        $('cal-progress').textContent = `${done} of 9 points`;
        while (nextIdx < 9 && els[order[nextIdx]].classList.contains('done')) nextIdx++;
        markNext();
        if (done === 9) {
          logEvent('calibration_done', null, { points: 9, clicks_per_point: 5 });
          setTimeout(() => (S.mode === 'tracker' ? runTrackerTest() : runValidation('initial')), 400);
        }
      }
    };
    els[i] = b; wrap.appendChild(b);
  });
  markNext();
  $('cal-progress').textContent = '0 of 9 points';
  logEvent('calibration_start');
}

const VAL_POS = [[50, 50], [22, 25], [78, 25], [22, 75], [78, 75]];
// Quick check during the lecture when checks run every 2 minutes or more often: three dots across the middle of the screen.
// They measure the left-right error, which is what star and beep scoring uses, and take about 6 seconds.
const MINI_POS = [[14, 50], [50, 50], [86, 50]];
// The quick check's outer dots sit at the star's and ring's left-right positions, so the correction is measured there.
function miniPos() {
  const l = probeTarget('ml'), r = probeTarget('mr'), W = window.innerWidth;
  if (!l || !r) return MINI_POS;
  return [[r1((l.x / W) * 100), 50], [50, 50], [r1((r.x / W) * 100), 50]];
}
const isMini = (phase) => phase === 'drift' && S.driftMin > 0 && S.driftMin <= 2;

async function runValidation(phase) {
  const inVideo = phase !== 'initial'; // 'drift' during the lecture, 'final' when it ends
  if (!inVideo) setPhase('validate');
  const host = inVideo ? $('chk-points') : $('val-points');
  host.innerHTML = '';
  const W = window.innerWidth, H = window.innerHeight, diag = Math.hypot(W, H);
  const points = [], all = [];
  const mini = isMini(phase);
  for (const [px, py] of mini ? miniPos() : VAL_POS) {
    const dot = document.createElement('div');
    dot.className = 'vdot'; dot.style.left = `${px}%`; dot.style.top = `${py}%`;
    host.appendChild(dot);
    await sleep(mini ? 600 : 900);
    dot.classList.add('collect');
    S.collecting = [];
    await sleep(mini ? 1200 : 1500);
    const got = S.collecting; S.collecting = null;
    dot.remove();
    const tx = (px / 100) * W, ty = (py / 100) * H;
    const valid = got.filter((g) => g.x != null);
    const errs = valid.map((g) => Math.hypot(g.x - tx, g.y - ty));
    points.push({
      target_x: Math.round(tx), target_y: Math.round(ty), n: got.length, n_valid: valid.length,
      mean_x: r1(mean(valid.map((g) => g.x))), mean_y: r1(mean(valid.map((g) => g.y))),
      mean_error_px: r1(mean(errs)), median_error_px: r1(median(errs)),
      raw: valid.map((g) => [Math.round(g.x), Math.round(g.y)]),
      // head pose while looking at this dot (median), for correcting WebGazer for posture later
      ...(() => { const pk = (k) => { const v = got.map((q) => q[k]).filter((x) => x != null); return v.length ? r1(median(v)) : null; };
        return { pitch: pk('pitch'), yaw: pk('yaw'), face_dist: pk('face_dist'), lm_pitch: pk('lm_pitch') }; })(),
    });
    if (S.wetOn) { // the same dot, as WebEyeTrack saw it (stored inside points, so no database change is needed)
      const wv = got.filter((g) => g.wx != null), we = wv.map((g) => Math.hypot(g.wx - tx, g.wy - ty));
      Object.assign(points.at(-1), {
        wet_n: wv.length, wet_mean_x: wv.length ? r1(mean(wv.map((g) => g.wx))) : null, wet_mean_y: wv.length ? r1(mean(wv.map((g) => g.wy))) : null,
        wet_mean_error_px: wv.length ? r1(mean(we)) : null, wet_raw: wv.map((g) => [Math.round(g.wx), Math.round(g.wy)]),
      });
    }
    all.push(...got);
  }
  const allErr = points.flatMap((p) => p.raw.map(([x, y]) => Math.hypot(x - p.target_x, y - p.target_y)));
  const row = {
    session_id: S.sessionId, t_ms: Date.now(), video_t: inVideo ? r3(M.time()) : null, phase,
    mean_error_px: r1(mean(allErr)), median_error_px: r1(median(allErr)),
    error_pct_diag: allErr.length ? r3(mean(allErr) / diag) : null,
    n_samples: allErr.length, viewport_w: W, viewport_h: H, points, // 3 points = quick check, 5 = full check
  };
  const wetErr = points.flatMap((p) => (p.wet_raw || []).map(([x, y]) => Math.hypot(x - p.target_x, y - p.target_y)));
  // WebEyeTrack's overall error is kept in the session record and the summary; in the database it is inside points.
  S.log.checks.push({ ...row, wet_mean_error_px: wetErr.length ? r1(mean(wetErr)) : null, wet_error_pct_diag: wetErr.length ? r3(mean(wetErr) / diag) : null, wet_n: wetErr.length });
  up.push('calibration_checks', row);

  if (phase === 'initial') {
    // Your normal "looking at the screen" pose becomes the reference for head-turn detection.
    const pick = (k) => median(all.map((g) => g[k]).filter((v) => v != null));
    S.baseline = { yaw: pick('yaw'), pitch: pick('pitch'), roll: pick('roll'), lm_yaw: pick('lm_yaw'), lm_pitch: pick('lm_pitch'), eld: pick('eld') };
    logEvent('baseline_pose', null, S.baseline);
    await runReference();
    showResult(row);
  }
  return row;
}

function quality(row) {
  const e = row.error_pct_diag;
  if (e == null) return ['poor', 'No gaze data'];
  if (e <= 0.08) return ['good', 'Good'];
  if (e <= 0.14) return ['fair', 'Usable'];
  return ['poor', 'Poor, calibrate again'];
}

function showResult(row) {
  setPhase('result');
  layoutWatch();
  const [cls, word] = quality(row);
  const q = $('res-quality'); q.className = `quality ${cls}`; q.textContent = word;
  if (row.mean_error_px == null) {
    $('res-px').textContent = 'No data';
    $('res-text').textContent = "WebGazer didn't produce any gaze points. Check the lighting, make sure your face is in view, and calibrate again.";
  } else {
    $('res-px').innerHTML = `${Math.round(row.mean_error_px)}<small>px average error</small>`;
    $('res-text').textContent = `That's about ${Math.round(row.error_pct_diag * 100)}% of your screen. Under 8% is good for judging whether someone is looking at the video.`;
  }
  $('res-ref').textContent = `${refLine()} ${setupTip()}`.trim();
  webgazer.showPredictionPoints(true);
}

// ---------------- tracker test: WebGazer and WebEyeTrack across sitting positions ----------------
// No lecture. After one calibration sitting upright, the person takes each position in turn, presses Space, and looks
// at 9 dots. Both trackers are measured on the same dots, at the same moments, with head angle and distance from
// face analysis. Each position is saved as an accuracy check named posture_<key>, so tracker_comparison shows them.

function waitForSpace() {
  return new Promise((resolve) => {
    const h = (e) => {
      if (e.code !== 'Space' && e.key !== ' ') return;
      e.preventDefault();
      if (e.repeat) return;
      document.removeEventListener('keydown', h);
      resolve();
    };
    document.addEventListener('keydown', h);
  });
}

async function runTrackerTest() {
  setPhase('ttest');
  webgazer.showPredictionPoints(false);
  if (document.activeElement) document.activeElement.blur(); // so Space can't press a button
  const P = CONFIG.TTEST.POSTURES;
  S.ttest = { blocks: [], started: Date.now() };
  logEvent('tracker_test_start', null, { postures: P.map((p) => p.key) });
  for (const [i, p] of P.entries()) {
    $('tt-step').textContent = `Position ${i + 1} of ${P.length}`;
    $('tt-title').textContent = p.title;
    $('tt-text').textContent = p.text;
    $('tt-note').classList.remove('hide');
    await waitForSpace();
    $('tt-note').classList.add('hide');
    await sleep(700);
    S.ttest.blocks.push(await ttBlock(p));
  }
  logEvent('tracker_test_end');
  await finishTrackerTest();
}

async function ttBlock(p) {
  const T = CONFIG.TTEST, host = $('tt-points');
  host.innerHTML = '';
  const W = window.innerWidth, H = window.innerHeight, diag = Math.hypot(W, H);
  const pos = []; T.GRID.forEach((y) => T.GRID.forEach((x) => pos.push([x, y])));
  const points = [];
  for (const k of shuffled(pos.length)) {
    const [px, py] = pos[k];
    const dot = document.createElement('div');
    dot.className = 'vdot'; dot.style.left = `${px}%`; dot.style.top = `${py}%`;
    host.appendChild(dot);
    await sleep(T.SETTLE_MS);
    dot.classList.add('collect');
    S.collecting = []; S.collectingWet = [];
    const t0 = Date.now();
    await sleep(T.COLLECT_MS);
    const g = S.collecting, w = S.collectingWet; S.collecting = null; S.collectingWet = null;
    const secs = (Date.now() - t0) / 1000;
    dot.remove();
    const tx = (px / 100) * W, ty = (py / 100) * H;
    const gv = g.filter((q) => q.x != null), wv = w.filter((q) => q.x != null);
    const ge = gv.map((q) => Math.hypot(q.x - tx, q.y - ty)), we = wv.map((q) => Math.hypot(q.x - tx, q.y - ty));
    const pick = (k) => { const v = g.map((q) => q[k]).filter((x) => x != null); return v.length ? r1(median(v)) : null; };
    points.push({
      target_x: Math.round(tx), target_y: Math.round(ty), n: g.length, n_valid: gv.length,
      mean_x: gv.length ? r1(mean(gv.map((q) => q.x))) : null, mean_y: gv.length ? r1(mean(gv.map((q) => q.y))) : null,
      mean_error_px: ge.length ? r1(mean(ge)) : null, median_error_px: ge.length ? r1(median(ge)) : null,
      raw: gv.map((q) => [Math.round(q.x), Math.round(q.y)]),
      wet_n: wv.length, wet_mean_x: wv.length ? r1(mean(wv.map((q) => q.x))) : null, wet_mean_y: wv.length ? r1(mean(wv.map((q) => q.y))) : null,
      wet_mean_error_px: we.length ? r1(mean(we)) : null, wet_raw: wv.map((q) => [Math.round(q.x), Math.round(q.y)]),
      pitch: pick('pitch'), yaw: pick('yaw'), face_dist: pick('face_dist'),
      wg_hz: r1(g.length / secs), wet_hz: r1(w.length / secs),
    });
  }
  const allErr = points.flatMap((q) => q.raw.map(([x, y]) => Math.hypot(x - q.target_x, y - q.target_y)));
  const wetErr = points.flatMap((q) => q.wet_raw.map(([x, y]) => Math.hypot(x - q.target_x, y - q.target_y)));
  const row = {
    session_id: S.sessionId, t_ms: Date.now(), video_t: null, phase: `posture_${p.key}`,
    mean_error_px: allErr.length ? r1(mean(allErr)) : null, median_error_px: allErr.length ? r1(median(allErr)) : null,
    error_pct_diag: allErr.length ? r3(mean(allErr) / diag) : null,
    n_samples: allErr.length, viewport_w: W, viewport_h: H, points,
  };
  S.log.checks.push({ ...row, wet_mean_error_px: wetErr.length ? r1(mean(wetErr)) : null, wet_error_pct_diag: wetErr.length ? r3(mean(wetErr) / diag) : null, wet_n: wetErr.length });
  up.push('calibration_checks', row);
  const med = (k) => { const v = points.map((q) => q[k]).filter((x) => x != null); return v.length ? r1(median(v)) : null; };
  const side = (src) => {
    const e = src === 'wet' ? wetErr : allErr, xy = xyErr({ points }, src);
    return {
      error_px: e.length ? Math.round(mean(e)) : null, error_pct_diag: e.length ? r3(mean(e) / diag) : null,
      x_error_px: xy.x, y_shift_px: xy.y, samples: e.length,
      rate_hz: r1(mean(points.map((q) => (src === 'wet' ? q.wet_hz : q.wg_hz)))),
    };
  };
  const block = { key: p.key, label: p.label, t_ms: row.t_ms, head: { pitch: med('pitch'), yaw: med('yaw'), face_dist: med('face_dist') }, wg: side('wg'), wet: side('wet') };
  logEvent('posture_block', p.key, block);
  return block;
}

// Least-squares slope of y on x, over pairs where both exist (at least 3).
function slope(pairs) {
  const v = pairs.filter(([x, y]) => x != null && y != null);
  if (v.length < 3) return null;
  const mx = mean(v.map((q) => q[0])), my = mean(v.map((q) => q[1]));
  const sxx = v.reduce((a, [x]) => a + (x - mx) ** 2, 0);
  return sxx > 0 ? v.reduce((a, [x, y]) => a + (x - mx) * (y - my), 0) / sxx : null;
}

function trackerSummary() {
  const B = S.ttest ? S.ttest.blocks : [];
  const up0 = B.find((b) => b.key === 'upright'), up1 = B.find((b) => b.key === 'upright_again');
  const p0 = up0 ? up0.head.pitch : null;
  // How far the estimate moves down the screen per degree the head is lowered (MediaPipe pitch: lower = more negative).
  const tilt = B.filter((b) => b.key !== 'turned');
  const perDeg = (src) => { const m = slope(tilt.map((b) => [b.head.pitch, b[src].y_shift_px])); return m == null ? null : r1(-m); };
  const avg = (src, k) => { const v = B.map((b) => b[src][k]).filter((x) => x != null); return v.length ? Math.round(mean(v)) : null; };
  const spread = (src) => { const v = B.map((b) => b[src].y_shift_px).filter((x) => x != null); return v.length ? Math.max(...v) - Math.min(...v) : null; };
  const drift = (src) => (up0 && up1 && up0[src].y_shift_px != null && up1[src].y_shift_px != null ? up1[src].y_shift_px - up0[src].y_shift_px : null);
  return {
    mode: 'tracker_test', blocks: B,
    head_pitch_range_deg: (() => { const v = B.map((b) => b.head.pitch).filter((x) => x != null); return v.length ? r1(Math.max(...v) - Math.min(...v)) : null; })(),
    upright_pitch: p0,
    compare: {
      wg: { mean_error_px: avg('wg', 'error_px'), mean_x_error_px: avg('wg', 'x_error_px'), y_shift_per_degree_px: perDeg('wg'), y_shift_spread_px: spread('wg'), upright_drift_px: drift('wg'), rate_hz: avg('wg', 'rate_hz') },
      wet: { mean_error_px: avg('wet', 'error_px'), mean_x_error_px: avg('wet', 'x_error_px'), y_shift_per_degree_px: perDeg('wet'), y_shift_spread_px: spread('wet'), upright_drift_px: drift('wet'), rate_hz: avg('wet', 'rate_hz') },
    },
    webeyetrack: {
      ready: S.wetReady, error: S.wetError, results: S.wetN, calibration_points_sent: S.wetCalibSent,
      median_frame_ms: S.wetMs.length ? Math.round(median(S.wetMs)) : null,
    },
    duration_s: S.ttest ? Math.round((Date.now() - S.ttest.started) / 1000) : null,
  };
}

async function finishTrackerTest() {
  if (S.finished) return;
  S.finished = true;
  S.timers.forEach(clearInterval);
  try { webgazer.pause(); webgazer.showPredictionPoints(false); webgazer.showVideoPreview(false); } catch { /* ignore */ }
  logEvent('session_end');
  if (document.fullscreenElement) { try { await document.exitFullscreen(); } catch { /* ignore */ } }
  S.log.summary = trackerSummary();
  up.push('session_summaries', { session_id: S.sessionId, ended_at: new Date().toISOString(), summary: S.log.summary, blendshape_names: S.bsNames });
  setPhase('report');
  renderTrackerReport();
  S.timers.push(setInterval(() => up.flush(), 3000));
  await up.flush();
  renderTrackerReport();
  try { webgazer.stopVideo(); } catch { /* ignore */ }
  if (S.faceFrame) S.faceFrame.remove();
  if (S.wetFrame) S.wetFrame.remove();
}

const TT_COLORS = { wg: '#D55E00', wet: '#0072B2' };

// Up-down shift per position, both trackers side by side. Bars start at zero: + means the tracker placed your gaze
// lower than the dots, − higher. Under each position, how much lower or higher your head was than upright.
function ttChartSVG(sum) {
  const B = sum.blocks.filter((b) => b.wg.y_shift_px != null || b.wet.y_shift_px != null);
  if (!B.length) return '';
  const W = 760, H = 340, x0 = 64, x1 = W - 16, y0 = 64, y1 = H - 58;
  const vals = B.flatMap((b) => [b.wg.y_shift_px, b.wet.y_shift_px]).filter((v) => v != null);
  // Axis from the lowest to the highest shift, always including zero, in round steps.
  const lo0 = Math.min(0, ...vals), hi0 = Math.max(0, ...vals), span = Math.max(100, hi0 - lo0);
  const step = [50, 100, 200, 250, 500, 1000].find((st) => span / st <= 5) || 2000;
  const pad = span * 0.08; // room for the value labels
  const top_ = Math.max(step, Math.ceil((hi0 + pad) / step) * step), bot = lo0 < 0 ? Math.floor((lo0 - pad) / step) * step : 0;
  const y = (v) => y0 + ((top_ - v) / (top_ - bot)) * (y1 - y0);
  const ticks = []; for (let t = bot; t <= top_; t += step) ticks.push(t);
  const band = (x1 - x0) / B.length, bw = Math.min(30, band / 3.2);
  const tilt = (b) => (b.head.pitch == null || sum.upright_pitch == null ? '' : (() => { const d = b.head.pitch - sum.upright_pitch; return Math.abs(d) < 1 ? 'head level' : `head ${Math.abs(d).toFixed(0)}° ${d < 0 ? 'lower' : 'higher'}`; })());
  let out = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="How far each tracker placed your gaze above or below the dots, in each position" style="width:100%;height:auto;font:12px var(--body)">`;
  out += `<text x="${x0}" y="18" fill="var(--ink)" font-size="14" font-weight="600">Up-down shift in each position</text>`;
  out += `<text x="${x0}" y="36" fill="var(--muted)">+ means the tracker placed your gaze below the dots, − above. Closer to zero is better.</text>`;
  out += `<g transform="translate(${x1 - 196},14)"><rect width="12" height="12" fill="${TT_COLORS.wg}"/><text x="18" y="10" fill="var(--ink)">WebGazer</text><rect x="98" width="12" height="12" fill="${TT_COLORS.wet}"/><text x="116" y="10" fill="var(--ink)">WebEyeTrack</text></g>`;
  ticks.forEach((t) => { out += `<line x1="${x0}" x2="${x1}" y1="${y(t)}" y2="${y(t)}" stroke="var(--line)" stroke-width="${t === 0 ? 1.5 : 0.75}"/><text x="${x0 - 8}" y="${y(t) + 4}" text-anchor="end" fill="var(--muted)">${t > 0 ? '+' : ''}${t}</text>`; });
  out += `<text x="14" y="${(y0 + y1) / 2}" transform="rotate(-90 14 ${(y0 + y1) / 2})" text-anchor="middle" fill="var(--muted)">px</text>`;
  B.forEach((b, i) => {
    const cx = x0 + band * (i + 0.5);
    [['wg', -1], ['wet', 1]].forEach(([src, side]) => {
      const v = b[src].y_shift_px; if (v == null) return;
      const bx = cx + (side < 0 ? -bw - 2 : 2), topY = Math.min(y(v), y(0)), h = Math.abs(y(v) - y(0));
      out += `<rect x="${bx}" y="${topY}" width="${bw}" height="${Math.max(1, h)}" fill="${TT_COLORS[src]}"><title>${b.label}, ${src === 'wg' ? 'WebGazer' : 'WebEyeTrack'}: ${v > 0 ? '+' : ''}${v} px</title></rect>`;
      out += `<text x="${bx + bw / 2}" y="${v >= 0 ? y(v) - 4 : y(v) + 13}" text-anchor="middle" fill="var(--ink)" font-size="11">${v > 0 ? '+' : ''}${v}</text>`;
    });
    out += `<text x="${cx}" y="${y1 + 20}" text-anchor="middle" fill="var(--ink)">${esc(b.label)}</text>`;
    out += `<text x="${cx}" y="${y1 + 36}" text-anchor="middle" fill="var(--muted)" font-size="11">${tilt(b)}</text>`;
  });
  return `${out}</svg>`;
}

function renderTrackerReport() {
  const sum = S.log.summary; if (!sum) return;
  const C = sum.compare, B = sum.blocks;
  const px = (v) => (v == null ? '–' : `${Math.round(v)} px`);
  const sh = (v) => (v == null ? '–' : `${v > 0 ? '+' : ''}${Math.round(v)} px`);
  const pctOf = (b, src) => (b[src].error_pct_diag == null ? '' : ` <span class="muted small">(${pct(b[src].error_pct_diag)})</span>`);
  const rel = (b) => (b.head.pitch == null || sum.upright_pitch == null ? '–' : (() => { const d = b.head.pitch - sum.upright_pitch; return Math.abs(d) < 1 ? 'about level' : `${Math.abs(d).toFixed(1)}° ${d < 0 ? 'lower' : 'higher'}`; })());
  const rows = B.map((b) => `<tr><td>${esc(b.label)}</td><td>${rel(b)}</td><td>${b.head.face_dist == null ? '–' : `${Math.round(b.head.face_dist)} cm`}</td><td>${px(b.wg.error_px)}${pctOf(b, 'wg')}</td><td>${px(b.wg.x_error_px)}</td><td>${sh(b.wg.y_shift_px)}</td><td>${px(b.wet.error_px)}${pctOf(b, 'wet')}</td><td>${px(b.wet.x_error_px)}</td><td>${sh(b.wet.y_shift_px)}</td></tr>`).join('');

  // The main finding, computed: how much each tracker's estimate moves per degree of head lowering.
  const a = C.wg.y_shift_per_degree_px, b = C.wet.y_shift_per_degree_px;
  let verdict;
  if (a == null || b == null) verdict = 'There were not enough positions with both trackers and a measured head angle to compare how each one handles head tilt.';
  else {
    const better = Math.abs(b) < Math.abs(a) * 0.6 ? 'WebEyeTrack held up clearly better to head tilt.' : Math.abs(a) < Math.abs(b) * 0.6 ? 'WebGazer held up clearly better to head tilt.' : 'Neither tracker handled head tilt clearly better than the other.';
    verdict = `For every degree you lowered your head, WebGazer moved its estimate about <b>${Math.abs(a)} px ${a >= 0 ? 'down' : 'up'}</b> the screen, and WebEyeTrack about <b>${Math.abs(b)} px ${b >= 0 ? 'down' : 'up'}</b>. ${better}`;
  }
  if (sum.head_pitch_range_deg != null && sum.head_pitch_range_deg < 5) verdict += ' Your head angle changed by less than 5° across the positions, so this comparison is weak.';

  const saved = up.enabled ? TABLES.map((t) => `<tr><td>${t}</td><td>${up.sent[t].toLocaleString()}</td><td>${up.queued[t].toLocaleString()}</td></tr>`).join('') : '';
  const allSaved = up.enabled && up.pending() === 0 && !up.lastError;
  const saveStatus = !up.enabled
    ? '<div class="status"><span class="dot"></span><span>This session lives only on this device. Download it below before you close the tab.</span></div>'
    : allSaved
      ? `<div class="status ok"><span class="dot"></span><span>Everything reached the database. Session id <code>${S.sessionId}</code>.</span></div>`
      : `<div class="status bad"><span class="dot"></span><span>${up.pending().toLocaleString()} rows haven't reached the database yet${up.lastError ? ` (${esc(up.lastError)})` : ''}. Keep this tab open, try again, and download a copy.</span></div>`;
  const W = sum.webeyetrack;

  $('report').innerHTML = `
    <header>
      <h1>${esc(S.participant)}'s tracker test</h1>
      <p class="muted">${esc(S.device)} · ${B.length} positions · about ${Math.round((sum.duration_s || 0) / 60)} minutes</p>
    </header>

    <div class="metrics">
      <div class="metric"><b>${px(C.wg.mean_error_px)}</b><span>WebGazer's average error across positions</span></div>
      <div class="metric"><b>${px(C.wet.mean_error_px)}</b><span>WebEyeTrack's average error across positions</span></div>
      <div class="metric"><b>${sum.head_pitch_range_deg == null ? '–' : `${sum.head_pitch_range_deg}°`}</b><span>range of head tilt you covered</span></div>
    </div>

    <p class="verdict">${verdict}</p>

    <section class="block">
      ${ttChartSVG(sum)}
    </section>

    <section class="block">
      <h2>Each position</h2>
      <p class="muted">Error is the average distance between each dot and where the tracker placed your gaze. Left-right error is what star and beep scoring uses. Head angle and distance come from face analysis, measured against your first, upright position.</p>
      <div class="tscroll"><table class="data">
        <tr><th rowspan="2">Position</th><th rowspan="2">Head vs upright</th><th rowspan="2">Distance</th><th colspan="3">WebGazer</th><th colspan="3">WebEyeTrack</th></tr>
        <tr><th>Error</th><th>Left-right</th><th>Up-down shift</th><th>Error</th><th>Left-right</th><th>Up-down shift</th></tr>
        ${rows}
      </table></div>
      <p class="small muted" style="margin-top:10px">Upright again versus upright, the same posture a few minutes apart: WebGazer's up-down shift changed by ${sh(C.wg.upright_drift_px)}, WebEyeTrack's by ${sh(C.wet.upright_drift_px)}. Change there comes from time, not posture.</p>
      <p class="small muted">Estimates per second while measuring: WebGazer ${C.wg.rate_hz ?? '–'}, WebEyeTrack ${C.wet.rate_hz ?? '–'}${W && W.median_frame_ms != null ? ` (${W.median_frame_ms} ms per frame)` : ''}. WebEyeTrack received ${W ? W.calibration_points_sent : 0} calibration points.</p>
    </section>

    <section class="block">
      <h2>Save your data</h2>
      ${saveStatus}
      ${up.enabled ? `<div class="tscroll"><table class="data"><tr><th>Table</th><th>Saved</th><th>Recorded</th></tr>${saved}</table></div>` : ''}
      <div class="actions">
        ${up.enabled && !allSaved ? '<button id="retry" type="button">Try saving again</button>' : ''}
        <button id="dl-json" type="button">Download everything (JSON)</button>
      </div>
      <p class="hint">In Supabase, each position is a row in <code>tracker_comparison</code> with phase <code>posture_…</code>.</p>
    </section>`;

  $('dl-json').onclick = () => { S.dl = true; download(`gaze-${slug()}-tracker-test.json`, JSON.stringify({ ...S.log, blendshape_names: S.bsNames }), 'application/json'); };
  if ($('retry')) $('retry').onclick = async () => { await up.flush(); renderTrackerReport(); };
}

// ---------------- reference clips: what talking and looking down look like for you ----------------
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function jawStdSeries(vals) { // rolling std over 20 samples, the same window the live talking rule uses
  const out = [];
  for (let i = 19; i < vals.length; i++) {
    const w = vals.slice(i - 19, i + 1), m = mean(w);
    out.push(Math.sqrt(w.reduce((a, v) => a + (v - m) ** 2, 0) / (w.length - 1)));
  }
  return out;
}

async function recordClip(ms) {
  const rows = [], end = Date.now() + ms;
  while (Date.now() < end && !S.refSkip) {
    const f = S.face;
    if (S.mpReady && Date.now() - f.t < 800 && f.present) rows.push({ jaw: f.jaw_open, eld: f.eye_look_down, pitch: f.pitch, yaw: f.yaw });
    await sleep(100);
  }
  return rows;
}

async function runReference() {
  S.ref = null;
  if (!S.mpReady) return; // needs face analysis; without it the standard thresholds are used
  setPhase('reference');
  $('ref-skip').onclick = () => { S.refSkip = true; };
  const clip = async (n, title, text, say, ms) => {
    S.refSkip = false;
    $('ref-step').textContent = `Step ${n} of 2`; $('ref-title').textContent = title; $('ref-text').textContent = text;
    const el = $('ref-say'); el.hidden = !say; el.textContent = say || '';
    for (let i = 3; i > 0 && !S.refSkip; i--) { $('ref-count').textContent = i; await sleep(1000); }
    let rows = null;
    if (!S.refSkip) { $('ref-count').textContent = 'Now'; rows = await recordClip(ms); }
    const skipped = S.refSkip;
    $('ref-count').textContent = '';
    return skipped ? null : rows;
  };
  const speech = await clip(1, 'Say this out loud', 'Speak normally, as if talking to a neighbour.', 'The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.', 6000);
  const note = await clip(2, 'Look down at your notepad', 'Look at the spot where your notepad will be, as if you were writing. Keep your head where it normally sits.', '', 4000);

  const out = { speech: null, notepad: null };
  if (speech) {
    const jaws = speech.map((r) => r.jaw).filter((v) => v != null);
    const sd = jaws.length >= 25 ? median(jawStdSeries(jaws)) : null;
    const jmax = jaws.length ? Math.max(...jaws) : null;
    out.speech = { n: jaws.length, jstd: r3(sd), jmax: r3(jmax), valid: sd != null && sd >= 0.02 && jmax >= 0.1 };
  }
  if (note) {
    const keep = note.slice(10); // the first second is the eyes moving down
    const el = keep.map((r) => r.eld).filter((v) => v != null);
    const eld = el.length >= 15 ? median(el) : null;
    out.notepad = { n: el.length, eld: r3(eld), pitch: r1(median(keep.map((r) => r.pitch).filter((v) => v != null))), valid: eld != null && eld >= 0.3 };
  }
  const R = CONFIG.REF;
  const t = { eyes_down: CONFIG.EYES_DOWN, talk_std: CONFIG.TALK_STD, personal: { eyes_down: false, talking: false } };
  if (CONFIG.PERSONAL_THRESHOLDS) {
    if (out.notepad && out.notepad.valid) { t.eyes_down = r3(clamp(R.DOWN_FRAC * out.notepad.eld, R.DOWN_MIN, R.DOWN_MAX)); t.personal.eyes_down = true; }
    if (out.speech && out.speech.valid) { t.talk_std = r3(clamp(R.SPEECH_FRAC * out.speech.jstd, R.TALK_MIN, R.TALK_MAX)); t.personal.talking = true; }
  }
  S.ref = { ...out, thresholds: t };
  logEvent('reference_clips', null, S.ref);
}

// Tells the person when their camera is probably below their face (laptop on the lap), which makes looking at the screen read as "eyes down".
function setupTip() {
  const b = S.baseline; if (!b || b.eld == null) return '';
  if (b.eld < 0.45) return '';
  const high = thr().eyes_down >= CONFIG.EYES_DOWN_CEIL - 0.001;
  return `Your eyes point down a lot even when you look at the screen (score ${r3(b.eld)}, head angle ${r1(b.pitch)}°), which usually means the camera is below your face, as when a laptop sits on your lap. The looking-down cutoff was raised to ${thr().eyes_down} so that watching isn't counted as looking down.${high ? " For you, eyes-down can't tell looking at the screen from looking at a notepad in this setup." : ''} For cleaner readings, put the laptop on a desk or on books so the camera is level with your eyes, then calibrate again.`;
}

function refLine() {
  const t = S.ref && S.ref.thresholds;
  if (!t) return 'The reference clips were skipped, so the standard thresholds are used.';
  const down = t.personal.eyes_down
    ? `Looking down: your eyes-down score was ${S.ref.notepad.eld} at the notepad, so the cutoff is ${t.eyes_down}.`
    : `Looking down: no clear reading, so the standard cutoff of ${CONFIG.EYES_DOWN} is used.`;
  const talk = t.personal.talking
    ? `Talking: your jaw signal was ${S.ref.speech.jstd} while speaking, so the cutoff is ${t.talk_std}.`
    : `Talking: no clear reading, so the standard cutoff of ${CONFIG.TALK_STD} is used.`;
  return `${down} ${talk}`;
}

// ---------------- watching ----------------
function boxRect() {
  const vw = window.innerWidth, vh = window.innerHeight;
  const side = S.askA ? vw * CONFIG.APROBES.SIDE_MARGIN * 2 : 40; // with attention probes, leave margins for the star and ring
  const w = Math.max(320, Math.min(vw - side, (vh - 190) * 16 / 9));
  return { left: (vw - w) / 2, top: 16, width: w, height: (w * 9) / 16 };
}

function layoutWatch() {
  const r = boxRect();
  Object.assign($('vbox').style, { left: `${r.left}px`, top: `${r.top}px`, width: `${r.width}px`, height: `${r.height}px` });
  Object.assign($('vbar').style, { left: `${r.left}px`, top: `${r.top + r.height + 12}px`, width: `${r.width}px` });
  const mk = $('marks'); Object.assign(mk.style, { left: `${r.left}px`, width: `${r.width}px` });
  const mt = $('marks-title'); Object.assign(mt.style, { left: `${r.left}px`, width: `${r.width}px` });
  S.videoRect = { left: Math.round(r.left), top: Math.round(r.top), width: Math.round(r.width), height: Math.round(r.height) };
  S.screen = { w: window.innerWidth, h: window.innerHeight };
  placeRing();
}

function logLayout() {
  logEvent('layout', null, { rect: S.videoRect, viewport_w: window.innerWidth, viewport_h: window.innerHeight, fullscreen: !!document.fullscreenElement });
}

function onVideo(x, y) {
  const r = S.videoRect; if (!r || x == null) return null;
  const mx = r.width * CONFIG.VIDEO_MARGIN, my = r.height * CONFIG.VIDEO_MARGIN;
  return x >= r.left - mx && x <= r.left + r.width + mx && y >= r.top - my && y <= r.top + r.height + my;
}

function initMarks() {
  const host = $('marks'); host.innerHTML = '';
  MARKS.forEach((m) => {
    const b = document.createElement('button');
    b.type = 'button'; b.dataset.id = m.id;
    b.innerHTML = `<kbd>${m.key.toUpperCase()}</kbd>${m.name}`;
    b.onmousedown = (e) => e.preventDefault(); // keep keyboard focus off the button so Space never toggles it
    b.onclick = () => toggleMark(m.id);
    host.appendChild(b);
  });
}

function toggleMark(id) {
  if (S.labels.has(id)) { S.labels.delete(id); logEvent('label_end', id); if (id === 'yawn') yawnBadge(false); }
  else {
    S.labels.add(id); logEvent('label_start', id);
    if (id === 'yawn') { // a yawn lasts seconds, so the mark ends by itself and shows a badge, even when the marks bar is hidden
      yawnBadge(true);
      S.yawnTimer = setTimeout(() => { if (S.labels.has('yawn')) { S.labels.delete('yawn'); logEvent('label_end', 'yawn', { auto: true }); yawnBadge(false); document.querySelectorAll('#marks button').forEach((b) => b.classList.toggle('on', S.labels.has(b.dataset.id))); } }, CONFIG.YAWN_MARK_MAX_S * 1000);
    }
  }
  document.querySelectorAll('#marks button').forEach((b) => b.classList.toggle('on', S.labels.has(b.dataset.id)));
}

function yawnBadge(on) { clearTimeout(S.yawnTimer); $('ymark').classList.toggle('show', on); }

async function startWatching() {
  if (S.askA) { try { S.audio = S.audio || new AudioContext(); S.audio.resume(); } catch { S.audio = null; } } // made on the click, so the browser allows the beep
  S.adaptRows = []; S.altStates = new Map(); // a new watching run starts from a clean baseline
  webgazer.showPredictionPoints(false);
  setPhase('watch');
  layoutWatch();
  if (!document.fullscreenElement) toast('Not in full screen. Press F to go full screen. Accuracy is best on the screen you calibrated on.');
  await sleep(200);
  S.nextCheckAt = S.driftMin > 0 ? S.driftMin * 60 : Infinity;
  S.lastVt = 0;
  document.addEventListener('keydown', onKey);
  S.timers.push(setInterval(sampleTick, 1000 / CONFIG.SAMPLE_HZ));
  S.timers.push(setInterval(renderTransport, 250));
  document.addEventListener('visibilitychange', () => logEvent('visibility', null, { visible: document.visibilityState === 'visible' }));
  logLayout();
  const plan = S.askQ ? questionPlan(M.videoId, M.duration) : { graded: false, items: [] };
  S.qs = plan.items; S.qNext = 0; S.qResults = [];
  logEvent('question_plan', null, { on: S.askQ, graded: plan.graded, times: S.qs.map((q) => q.t) });
  const checkTimes = [];
  if (S.driftMin > 0) for (let t = S.driftMin * 60; t < (M.duration || 0) - (CONFIG.FINAL_CHECK ? 60 : 0); t += S.driftMin * 60) checkTimes.push(t);
  const recalT = S.recalOn && (M.duration || 0) > CONFIG.RECAL.AT_S + 120 ? CONFIG.RECAL.AT_S : null;
  S.recalDone = !recalT;
  const busyTimes = recalT ? [...checkTimes, recalT] : checkTimes;
  // Run 5: the warm-up comes after recalibration; the real probes and check-ins start once it has had time to finish.
  const warm = S.askA && hasSlow() && CONFIG.APROBES.SLOW.WARMUP && (M.duration || 0) > 600;
  S.warmAt = warm ? (recalT ? recalT + 10 : 20) : null; S.warmDone = !warm;
  const aStart = warm ? S.warmAt + 60 + 18 * CONFIG.APROBES.SLOW.WARMUP_N : recalT ? recalT + 20 : CONFIG.APROBES.START_S;
  const pStart = warm ? aStart + CONFIG.APROBES.SLOW.RAMP_S + CONFIG.APROBES.SLOW.HOLD_S + 5 : recalT ? recalT + 30 : 45;
  S.probes = S.askP ? probePlan(M.duration, S.qs.map((q) => q.t), busyTimes, Math.random, pStart) : []; S.pNext = 0; S.pResults = [];
  logEvent('probe_plan', null, { on: S.askP, times: S.probes.map((p) => p.t) });
  S.aprobes = S.askA ? aprobePlan(M.duration, S.qs.map((q) => q.t), busyTimes, S.probes, Math.random, aStart) : []; S.aNext = 0; S.aResults = []; S.aPractice = [];
  S.trigFrom = aStart; S.trigN = 0; S.offSince = null; S.lastProbeEndVt = null; S.inTrigger = false; // Run 6
  // Run 6b: give every scheduled probe its own check-in, right after it, so each probe has a label.
  if (CONFIG.APROBES.CHECKIN_EVERY && S.askP) {
    const lead = Math.max(...CONFIG.APROBES.TYPES.map(aSpan)) + CONFIG.APROBES.PAIR_GAP_S;
    S.aprobes.forEach((a, i) => {
      if (a.pair || !SLOW_KINDS.has(a.kind)) return;
      const id = `pa${i + 1}`;
      a.pair = id;
      S.probes.push({ id, t: r3(a.t + lead) });
    });
    S.probes.sort((x, y) => x.t - y.t);
  }
  logEvent('checkin_plan', null, { times: S.probes.map((p) => [p.id, p.t]), pairs: S.aprobes.map((a) => [a.id, a.pair]) });
  logEvent('aprobe_plan', null, { on: S.askA, items: S.aprobes, warmup_at: S.warmAt });
  S.selfCatches = []; hideZbar(); applyNatural();
  $('ap-ring').classList.toggle('show', S.aprobes.some((a) => a.kind === 'beep'));
  if (S.aprobes.length) await (hasGazeProbes() ? runPractice() : slowIntro());
  logEvent('watch_start');
  if (S.recOn) startRec();
  M.play();
  $('keys').classList.add('show');
  setTimeout(() => $('keys').classList.remove('show'), 7000);
}

function onMediaState(st) {
  if (S.phase !== 'watch') return;
  const names = { 0: 'ended', 1: 'play', 2: 'pause', 3: 'buffering' };
  if (names[st]) logEvent(names[st] === 'ended' ? 'ended' : names[st], null, S.autoPause ? { by: 'app' } : null);
  if (st === 0) finish('ended');
  renderTransport();
}

function renderTransport() {
  if (S.phase !== 'watch') return;
  const t = M.time(), d = M.duration || 0;
  $('vtime').textContent = `${fmtTime(t)} / ${fmtTime(d)}`;
  $('vprog').firstElementChild.style.width = d ? `${Math.min(100, (t / d) * 100)}%` : '0%';
  $('pp').textContent = M.playing() ? 'Pause' : 'Play';
  $('vpaused').classList.toggle('show', !M.playing() && !S.inCheck && !S.inQuestion && !S.inPractice && !S.finished && M.state !== 3);
  renderSave();
}

function buildSample(now, o = {}) {
  const gFresh = now - S.gaze.t < 500 && S.gaze.x != null;
  const lmFresh = now - S.lm.t < 600;
  const f = S.face;
  const face = S.mpReady ? (now - f.t < 800 ? f.present : null) : null;
  const playing = o.playing != null ? o.playing : M.playing();
  const s = {
    session_id: S.sessionId, t_ms: now, video_t: r3(M.time()),
    phase: S.inQuestion ? 'question' : S.inCheck ? 'drift_check' : 'watch',
    playing, visible: document.visibilityState === 'visible', fullscreen: !!document.fullscreenElement,
    gaze_x: gFresh ? Math.round(S.gaze.x) : null, gaze_y: gFresh ? Math.round(S.gaze.y) : null,
    face_wg: now - S.gaze.t < 500 ? gFresh : null,
    on_video: gFresh ? onVideo(S.gaze.x, S.gaze.y) : null,
    lm_yaw: lmFresh ? S.lm.yaw : null, lm_pitch: lmFresh ? S.lm.pitch : null,
    face, yaw: face ? f.yaw : null, pitch: face ? f.pitch : null, roll: face ? f.roll : null,
    brow_down: face ? f.brow_down : null, brow_inner_up: face ? f.brow_inner_up : null,
    blink: face ? f.blink : null, eye_look_down: face ? f.eye_look_down : null, eye_squint: face ? f.eye_squint : null,
    mouth_frown: face ? f.mouth_frown : null, jaw_open: face ? f.jaw_open : null,
    face_dist: face ? f.face_dist : null, face_x: face ? f.face_x : null, face_y: face ? f.face_y : null,
    blendshapes: face ? f.bs : null, labels: [...S.labels],
  };
  if (S.wetOn) { // WebEyeTrack's gaze, when it is running (kept on this device even if the database lacks the columns)
    const w = wetNow(now);
    s.wet_x = w ? Math.round(w.x) : null; s.wet_y = w ? Math.round(w.y) : null;
    s.wet_open = S.wetReady && now - S.wet.t < CONFIG.WET.FRESH_MS ? S.wet.open : null;
  }
  const win = windowOf(s);
  s.state = classify(s, win);
  S.lastAlt = classify(s, win, !S.adaptive); // the other way of reading the same row, kept for the side-by-side in the report
  s.attn = s.state === 'not_playing' ? null : (CONFIG.WEIGHTS[s.state] ?? 0);
  return s;
}

// Short trailing window (about 2 s) so one noisy frame can't flip the reading.
// WebGazer sometimes places the gaze beyond the edge of the screen, usually below it when the eyelids lower.
// That can't be a look at the video, and it isn't a reliable look away either, so it is left out of "eyes off the video".
function gazeOnScreen(r) {
  if (!CONFIG.IGNORE_OFFSCREEN_GAZE || !S.screen || r.gaze_x == null || r.gaze_y == null) return true;
  return r.gaze_x >= 0 && r.gaze_x <= S.screen.w && r.gaze_y >= 0 && r.gaze_y <= S.screen.h;
}

function windowOf(cur) {
  const rows = S.log.samples;
  const from = Math.max(S.winFrom || 0, rows.length - 19);
  const w = rows.slice(from); w.push(cur);
  const vals = (arr, k) => arr.map((r) => r[k]).filter((v) => v != null && !Number.isNaN(v));
  const b = S.baseline || {};
  const out = {};
  const last5 = w.slice(-5);
  const ys = vals(last5, 'yaw'), ps = vals(last5, 'pitch');
  if (b.yaw != null && ys.length) out.dyaw = mean(ys.map((v) => Math.abs(angDiff(v, b.yaw))));
  if (b.pitch != null && ps.length) out.dpit = mean(ps.map((v) => angDiff(v, b.pitch)));
  const el = vals(w.slice(-10), 'eye_look_down');
  if (el.length >= 5) out.eld = mean(el);
  // Did the jaw open wide recently? That is a yawn, not speech, so it must not be read as talking.
  const w30 = rows.slice(Math.max(S.winFrom || 0, rows.length - Math.round(CONFIG.YAWN_QUIET_S * CONFIG.SAMPLE_HZ) + 1)); w30.push(cur);
  out.jwide = w30.some((r) => r.jaw_open != null && r.jaw_open > CONFIG.YAWN_JAW);
  const jw = vals(w, 'jaw_open');
  if (jw.length >= 10) {
    const m = mean(jw);
    out.jstd = Math.sqrt(jw.reduce((a, v) => a + (v - m) ** 2, 0) / (jw.length - 1));
    out.jmax = Math.max(...jw);
    out.jmean = m;
  }
  const nOff = Math.max(5, Math.round(CONFIG.GAZE_OFF_S * CONFIG.SAMPLE_HZ));
  const wOff = rows.slice(Math.max(S.winFrom || 0, rows.length - nOff + 1)); wOff.push(cur);
  const ov = wOff.filter(gazeOnScreen).map((r) => r.on_video).filter((v) => v != null);
  if (ov.length >= Math.ceil(nOff / 2)) out.off = ov.filter((v) => v === false).length / ov.length;
  return out;
}

function sampleTick() {
  if (S.finished) return;
  const s = buildSample(Date.now());
  S.log.samples.push(s); up.push('samples', s);
  S.altStates.set(s.t_ms, S.lastAlt);
  trackPosture(s);
  trackAdaptive(s);
  if (s.playing && Math.abs(s.video_t - S.lastVt) > 2.5 && S.lastVt > 0) logEvent('time_jump', null, { from: S.lastVt, to: s.video_t });
  S.lastVt = s.video_t;
  const free = !S.inCheck && !S.inQuestion && !S.inAProbe && !S.inWarmup && !S.inTrigger && s.playing;
  // Run 6: how long the tracker has read you as off the video, without a break.
  const TR = CONFIG.APROBES.TRIGGER;
  if (free && TR.OFF_STATES.includes(s.state)) { if (S.offSince == null) { S.offSince = s.t_ms; S.offState = s.state; } }
  else S.offSince = null;
  if (free && trigReady(s)) { const offS = (s.t_ms - S.offSince) / 1000; S.offSince = null; runTriggered(offS, S.offState); return; }
  if (free && !S.recalDone && s.video_t >= CONFIG.RECAL.AT_S) { S.recalDone = true; runRecalibration(); }
  else if (free && S.recalDone && !S.warmDone && s.video_t >= S.warmAt) { S.warmDone = true; runWarmup(); }
  else if (free && s.video_t >= S.nextCheckAt) {
    S.nextCheckAt += S.driftMin * 60;
    // the end-of-lecture check is coming anyway, so skip a periodic one in the last minute
    if (!(CONFIG.FINAL_CHECK && M.duration && s.video_t > M.duration - 60)) runDriftCheck();
  }
  else if (free && S.qNext < S.qs.length && s.video_t >= S.qs[S.qNext].t) { askQuestion(S.qNext++); }
  else if (free && S.aNext < S.aprobes.length && s.video_t >= S.aprobes[S.aNext].t) { runAProbe(S.aprobes[S.aNext++]); }
  else if (free && S.pNext < S.probes.length && s.video_t >= S.probes[S.pNext].t) { askProbe(S.pNext++); }
}

// Run 6: may a triggered probe start now? Off the video long enough, warm-up over, not too soon after the last probe or
// check-in, not just before something scheduled, and no more triggered probes than scheduled ones.
function trigReady(s) {
  const TR = CONFIG.APROBES.TRIGGER;
  if (!TR.ON || !S.askA || !hasSlow() || !S.warmDone || S.offSince == null) return false;
  if (s.t_ms - S.offSince < TR.HOLD_S * 1000) return false;
  const vt = s.video_t;
  if (S.lastProbeEndVt != null && vt - S.lastProbeEndVt < TR.MIN_GAP_S) return false;
  if (vt < (S.trigFrom || 0)) return false;
  const scheduled = S.aprobes.filter((a) => SLOW_KINDS.has(a.kind)).length;
  if ((S.trigN || 0) >= Math.round(scheduled * TR.MAX_PER_SCHEDULED)) return false;
  const ahead = [S.aprobes[S.aNext]?.t, S.probes[S.pNext]?.t, S.qs[S.qNext]?.t, S.nextCheckAt].filter((t) => t != null && Number.isFinite(t));
  if (ahead.some((t) => t >= vt && t - vt < TR.CLEAR_AHEAD_S)) return false;
  if (M.duration && vt > M.duration - CONFIG.APROBES.SLOW.RAMP_S - CONFIG.APROBES.SLOW.HOLD_S - 20) return false;
  return true;
}

// The thresholds in use: personal ones from the reference clips if they worked, otherwise the standard ones.
function thr() {
  const t = S.ref && S.ref.thresholds;
  let eyes = t ? t.eyes_down : CONFIG.EYES_DOWN;
  const screen = S.baseline && S.baseline.eld;
  if (CONFIG.SCREEN_LEVEL && screen != null) eyes = Math.min(CONFIG.EYES_DOWN_CEIL, Math.max(eyes, screen + CONFIG.SCREEN_MARGIN));
  return { eyes_down: r3(eyes), talk_std: t ? t.talk_std : CONFIG.TALK_STD };
}

// Was the looking-down cutoff raised because your eyes already point down at the screen?
function screenRaised() {
  const t = S.ref && S.ref.thresholds;
  const base = t ? t.eyes_down : CONFIG.EYES_DOWN;
  const screen = S.baseline && S.baseline.eld;
  return CONFIG.SCREEN_LEVEL && screen != null && thr().eyes_down > base + 0.001;
}

// Rules run in this order, and the first one that applies wins:
// no face, head turned, head tipped, looking down, talking, no gaze, eyes off the video, otherwise focused.
function classify(s, win, adaptive = S.adaptive) {
  if (!s.playing || !s.visible) return 'not_playing';
  const faceSeen = s.face != null ? s.face : s.face_wg;
  if (!faceSeen) return 'no_face';
  const b = S.baseline || {};
  const f = win || {};
  let turned = false, tilted = false, eyesDown = false, nodDown = false, dy = 0, dp = 0;
  const ab = adaptive ? adaptiveBase(s) : null; // your own recent level, or null while it is still warming up
  if (s.yaw != null && b.yaw != null) {
    dy = f.dyaw != null ? f.dyaw : Math.abs(angDiff(s.yaw, b.yaw));
    dp = f.dpit != null ? f.dpit : angDiff(s.pitch, b.pitch);
    const eld = f.eld != null ? f.eld : s.eye_look_down;
    if (ab && ab.pitch != null) dp += angDiff(b.pitch, ab.pitch); // head nod measured from your recent head level, not the calibration pose
    turned = dy > CONFIG.YAW_DEG;
    tilted = Math.abs(dp) > CONFIG.PITCH_DEG;
    eyesDown = eld != null && eld > (ab && ab.eld != null ? ab.eld + CONFIG.ADAPT_MARGIN : thr().eyes_down);
    nodDown = dp > CONFIG.DOWN_PITCH_DEG;
    if (S.natural && !CONFIG.NATURAL_EYES_DOWN) eyesDown = false;
  } else if (s.lm_yaw != null && b.lm_yaw != null) {
    turned = Math.abs(s.lm_yaw - b.lm_yaw) > CONFIG.LM_YAW; // fallback: WebGazer landmarks only
    tilted = Math.abs(s.lm_pitch - b.lm_pitch) > CONFIG.LM_PITCH;
  }
  // Eyes pointing down with a moderate head turn or tip is a notepad or phone beside or below you,
  // wherever you put it. It counts as looking down, not as turning away.
  if (turned && !(eyesDown && dy <= CONFIG.NOTEPAD_YAW_MAX)) return 'head_turned';
  if (tilted && !(eyesDown && dp > 0)) return 'head_tilted';
  if (eyesDown || nodDown) return 'looking_down';
  if (f.jstd != null && f.jstd > thr().talk_std && f.jmax > CONFIG.TALK_PEAK && (f.jmean == null || f.jmean >= CONFIG.TALK_MEAN) && !f.jwide) return 'talking';
  if (s.gaze_x == null) return 'no_gaze';
  const off = f.off != null ? f.off : (s.on_video === false && gazeOnScreen(s) ? 1 : 0);
  return off > CONFIG.GAZE_OFF_FRAC ? 'gaze_off' : 'focused';
}

// Self-adjusting baseline. Rows where your head faces the screen (yaw within YAW_DEG of your reference) are the "watching" rows:
// their median eyes-down score and head pitch are your own recent level. Rows with the head turned away are never used,
// so writing at a notepad beside you can't pull the baseline towards itself. Windows count playing time only.
function trackAdaptive(s) {
  const b = S.baseline;
  if (!b || b.yaw == null || !s.playing || !s.visible || s.phase !== 'watch' || s.face !== true) return;
  if (s.yaw == null || s.pitch == null || s.eye_look_down == null) return;
  if (Math.abs(angDiff(s.yaw, b.yaw)) > CONFIG.YAW_DEG) return;
  const A = S.adaptRows; A.push({ eld: s.eye_look_down, pitch: s.pitch });
  const keep = Math.max(CONFIG.ADAPT_WINDOW_S, CONFIG.ADAPT_PITCH_WINDOW_S) * CONFIG.SAMPLE_HZ;
  if (A.length > keep) A.splice(0, A.length - keep);
}

function adaptiveBase() {
  const A = S.adaptRows, need = Math.round(CONFIG.ADAPT_MIN_S * CONFIG.SAMPLE_HZ);
  if (A.length < need) return null;
  const eld = A.slice(-Math.round(CONFIG.ADAPT_WINDOW_S * CONFIG.SAMPLE_HZ)).map((r) => r.eld);
  const pit = A.slice(-Math.round(CONFIG.ADAPT_PITCH_WINDOW_S * CONFIG.SAMPLE_HZ)).map((r) => r.pitch);
  return { eld: median(eld), pitch: median(pit) };
}

function adaptiveRuleText() {
  const nat = S.natural && !CONFIG.NATURAL_EYES_DOWN;
  const nod = `Head nodded down more than ${CONFIG.DOWN_PITCH_DEG}° below your own recent head level (the median of the last ${CONFIG.ADAPT_PITCH_WINDOW_S} s with your head facing the screen)`;
  const eyes = ` or eyes pointing down more than ${CONFIG.ADAPT_MARGIN} above your own recent eyes-down level (the median of the last ${CONFIG.ADAPT_WINDOW_S} s facing the screen). For the first ${CONFIG.ADAPT_MIN_S} s the fixed cutoffs are used`;
  return nat ? `${nod}. Eyes pointing down on their own is not counted in natural watching.` : `${nod}${eyes}.`;
}

// People shift in their seat, rest a hand on their cheek, move the notepad. If a new head posture is held for
// POSE_SETTLE_S seconds, it becomes the new reference, so a lasting change in how you sit stops counting against you.
// Eyes-down is a head-relative signal, so it keeps working through this.
function trackPosture(s) {
  const b = S.baseline;
  if (!CONFIG.POSE_SETTLE_S || !b || b.yaw == null || s.yaw == null || !s.playing || S.inCheck || S.inQuestion) return;
  const dev = Math.abs(angDiff(s.yaw, b.yaw)) > CONFIG.YAW_DEG || Math.abs(angDiff(s.pitch, b.pitch)) > CONFIG.DOWN_PITCH_DEG;
  const pr = S.poseRun;
  if (!dev) { if (pr && s.t_ms - pr.lastDev > 1000) S.poseRun = null; return; }
  if (!pr) { S.poseRun = { start: s.t_ms, lastDev: s.t_ms, rows: [] }; }
  const r = S.poseRun; r.lastDev = s.t_ms; r.rows.push({ t: s.t_ms, yaw: s.yaw, pitch: s.pitch, roll: s.roll });
  if (s.t_ms - r.start < CONFIG.POSE_SETTLE_S * 1000) return;
  const tail = r.rows.filter((x) => x.t > s.t_ms - 10000);
  const sd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((q, v) => q + (v - m) ** 2, 0) / Math.max(1, a.length - 1)); };
  if (tail.length < 30 || sd(tail.map((x) => x.yaw)) > 4 || sd(tail.map((x) => x.pitch)) > 4) return; // wait until the posture settles
  const to = { yaw: r1(median(tail.map((x) => x.yaw))), pitch: r1(median(tail.map((x) => x.pitch))), roll: r1(median(tail.map((x) => x.roll).filter((v) => v != null))) };
  const from = { yaw: b.yaw, pitch: b.pitch, roll: b.roll };
  S.baseline = { ...b, ...to };
  S.poseChanges.push({ video_t: r3(s.video_t), after_s: r1((s.t_ms - r.start) / 1000), from, to });
  logEvent('posture_change', null, { after_s: r1((s.t_ms - r.start) / 1000), from, to });
  S.poseRun = null;
}

function shuffled(n) {
  const a = [...Array(n).keys()];
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

const RATING_LABELS = ['Not at all', 'A little', 'Somewhat', 'Mostly', 'Completely'];

async function askQuestion(i) {
  const item = S.qs[i];
  S.inQuestion = true; S.autoPause = true;
  M.pause();
  const mcq = item.kind === 'mcq';
  const order = mcq ? shuffled(item.options.length) : null; // the answers are shown in a random order
  const labels = mcq ? [...order.map((k) => item.options[k]), "I didn't catch this"] : RATING_LABELS;
  $('q-step').textContent = `Quick check ${i + 1} of ${S.qs.length}`;
  $('q-text').textContent = item.q;
  $('q-note').textContent = 'Not graded. Press a number key, or click an answer.';
  const host = $('q-options'); host.innerHTML = '';
  const t0 = performance.now();
  const choice = await new Promise((resolve) => {
    const onk = (e) => { const k = Number(e.key); if (k >= 1 && k <= labels.length) { e.preventDefault(); finish(k - 1); } };
    const finish = (idx) => { if (performance.now() - t0 < 400) return; document.removeEventListener('keydown', onk); resolve(idx); }; // ignore an accidental instant press
    labels.forEach((text, idx) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = mcq && idx === labels.length - 1 ? 'qopt dk' : 'qopt';
      b.innerHTML = `<kbd>${idx + 1}</kbd>${esc(text)}`;
      b.onmousedown = (e) => e.preventDefault();
      b.onclick = () => finish(idx);
      host.appendChild(b);
    });
    document.addEventListener('keydown', onk);
    $('q-overlay').classList.add('show');
  });
  const res = { id: item.id, kind: item.kind, question: item.q, asked_at: r3(M.time()), covers_from: item.from ?? (i ? S.qs[i - 1].t : 0), covers_to: item.to ?? item.t, rt_ms: Math.round(performance.now() - t0) };
  if (mcq) {
    const skipped = choice === labels.length - 1;
    const orig = skipped ? null : order[choice];
    Object.assign(res, { skipped, correct: !skipped && orig === item.answer, answer_text: skipped ? null : item.options[orig], correct_text: item.options[item.answer], order_shown: order });
  } else {
    res.rating = choice + 1;
  }
  S.qResults.push(res);
  logEvent('content_question', null, res);
  $('q-overlay').classList.remove('show');
  S.inQuestion = false; S.winFrom = S.log.samples.length; S.poseRun = null; // don't smooth across the pause
  M.play();
  setTimeout(() => { S.autoPause = false; }, 1500);
}

// Spread the check-ins through the lecture, a little randomly, keeping clear of quick questions,
// accuracy checks, the start and the end. Returns [] for very short videos.
function probePlan(duration, questionTimes = [], checkTimes = [], rand = Math.random, start = 45) {
  const P = CONFIG.PROBES, d = duration || 0;
  if (d < 120) return [];
  const n = Math.max(2, Math.round(d / P.EVERY_S));
  const busy = [...questionTimes, ...checkTimes];
  const ok = (t, chosen) => t >= start && t <= d - 20 && busy.every((b) => Math.abs(t - b) >= P.CLEAR_S) && chosen.every((c) => Math.abs(t - c) >= P.MIN_GAP_S);
  const chosen = [];
  for (let i = 1; i <= n; i++) {
    const target = Math.round((i * d) / (n + 1) + (rand() * 2 - 1) * P.JITTER_S);
    for (let off = 0; off <= 90; off += 5) {
      const cand = [target - off, target + off].find((t) => ok(t, chosen));
      if (cand != null) { chosen.push(cand); break; }
    }
  }
  return chosen.sort((a, b) => a - b).map((t, i) => ({ id: `p${i + 1}`, t }));
}

// Shows one question with answer buttons on the pause screen; resolves with the choice and the answer time.
function showChoices(step, text, labels, note) {
  $('q-step').textContent = step;
  $('q-text').textContent = text;
  $('q-note').textContent = note;
  const host = $('q-options'); host.innerHTML = '';
  const t0 = performance.now();
  return new Promise((resolve) => {
    const onk = (e) => { const k = Number(e.key); if (k >= 1 && k <= labels.length) { e.preventDefault(); finish(k - 1); } };
    const finish = (idx) => { if (performance.now() - t0 < 400) return; document.removeEventListener('keydown', onk); resolve({ choice: idx, rt: Math.round(performance.now() - t0) }); };
    labels.forEach((label, idx) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'qopt';
      b.innerHTML = `<kbd>${idx + 1}</kbd>${esc(label)}`;
      b.onmousedown = (e) => e.preventDefault();
      b.onclick = () => finish(idx);
      host.appendChild(b);
    });
    document.addEventListener('keydown', onk);
    $('q-overlay').classList.add('show');
  });
}

const MW_SCALE = ['Fully on the lecture', 'Mostly on the lecture', 'Half on the lecture, half elsewhere', 'Mostly elsewhere', 'Completely elsewhere'];
const mwAnswer = (level) => (level <= 2 ? 'on_lecture' : level === 3 ? 'mixed' : 'elsewhere');
const ANSWER_NAMES = { on_lecture: 'On the lecture', mixed: 'Half and half', elsewhere: 'Somewhere else' };
const answerText = (a, level) => (a == null ? '<span class="muted">no check-in</span>' : `${ANSWER_NAMES[a] || a}${level ? ` <span class="muted small">(${level})</span>` : ''}`);

// Zone-out check-in, as in thought-probe studies: where was your mind, were you watching and listening, and (if it had
// drifted) did you mean to, and had you noticed?
async function askProbe(i) {
  const item = S.probes[i];
  return askCheckin(item, `Check-in ${i + 1} of ${S.probes.length}`);
}

// Run 6: eyes and ears asked separately, because looking away is not the same as not listening (taking notes, thinking).
// Option 2 is the note-taking label: Run 5 showed note-taking reads as zoning out to the tracker.
const CHANNEL_SCALE = ['Watching and listening', 'Listening while taking notes', 'Listening while looking away for another reason (thinking, glancing off)', 'Watching, but not really listening', 'Neither'];
const CHANNEL_REPORT = ['both', 'notes', 'listening', 'watching', 'neither'];
const CHANNEL_REPORT_NAMES = { both: 'Watching and listening', notes: 'Listening, taking notes', listening: 'Listening, looking away', watching: 'Watching, not listening', neither: 'Neither' };

async function askCheckin(item, step) {
  S.inQuestion = true; S.autoPause = true;
  M.pause();
  // When a slow probe came just before, ask about the moment before you noticed it (or, if you didn't, about the
  // half minute it ran for), since that is the moment its reaction time measures.
  const sp = S.aResults.find((r) => r.pair === item.id && SLOW_KINDS.has(r.kind) && !r.skipped);
  const wording = !sp ? 'last_10s' : sp.key_rt_ms != null ? 'before_noticed' : 'missed';
  const qText = wording === 'before_noticed' ? `Just before you noticed ${SLOW_WHAT[sp.kind]}, where was your mind?`
    : wording === 'missed' ? `Over the last half minute ${SLOW_MISSED[sp.kind]}, and no S press came. During that time, where was your mind?`
      : 'Right before this question, in the last 10 seconds or so, where was your mind?';
  const qNote = wording === 'before_noticed' ? "Answer about that moment, not earlier. There's no right answer: everyone's mind wanders, and nobody is graded on this."
    : wording === 'missed' ? "Missing it is completely fine. There's no right answer: everyone's mind wanders, and nobody is graded on this."
      : "Answer about just the last few seconds, not earlier. There's no right answer: everyone's mind wanders, and nobody is graded on this.";
  // A 5-point scale, because attention is often partial ("drifting but still following").
  // 1-2 count as on the lecture, 3 as mixed, 4-5 as elsewhere; mw_level keeps the exact answer.
  const a1 = await showChoices(step, qText, MW_SCALE, qNote);
  const level = a1.choice + 1;
  // Run 6: the same moment, eyes and ears separately.
  const aC = await showChoices(step, 'And at that moment, were you watching the video, listening to it, both, or neither?', CHANNEL_SCALE, 'Looking away while still listening counts as listening.');
  const channelReport = CHANNEL_REPORT[aC.choice];
  let aware = null, rt2 = null, aboutTask = null, rt3 = null, intentional = null, rt4 = null;
  if (level >= 3) {
    // Run 6: deliberate vs spontaneous drifting are different things (Seli, Risko & Smilek 2016, Psychological Science).
    const a4 = await showChoices(step, 'Did your mind drift on purpose, or did it just happen?', ['I let it drift on purpose', 'It drifted without my meaning to'], '');
    intentional = a4.choice === 0; rt4 = a4.rt;
    const a3 = await showChoices(step, 'Were the other thoughts about the experiment itself (the fades, the blurs, the "press S", pressing keys)?', ['Yes, mostly about the experiment', 'No, about something else'], '');
    aboutTask = a3.choice === 0; rt3 = a3.rt;
    const a2 = await showChoices(step, 'Had you noticed your mind had drifted before this question appeared?', ['Yes, I had already noticed', 'No, I only noticed now'], '');
    aware = a2.choice === 0; rt2 = a2.rt;
  }
  const at = r3(M.time());
  const t = item.t ?? at;
  const res = { id: item.id, kind: 'probe', trigger: item.trigger || 'schedule', planned_t: item.planned_t ?? item.t ?? null, asked_at: at, wording, after_probe: sp ? sp.id : null,
    probe_kind: sp ? sp.kind : null, probe_channel: sp ? CHANNEL[sp.kind] : null,
    answer: mwAnswer(level), mw_level: level, channel_report: channelReport, intentional, about_task: aboutTask, aware,
    rt_ms: a1.rt, rt_channel_ms: aC.rt, rt2_ms: rt2, rt3_ms: rt3, rt4_ms: rt4,
    window_from: Math.max(0, t - CONFIG.PROBES.WINDOW_S), window_to: t };
  S.pResults.push(res);
  logEvent('thought_probe', null, res);
  $('q-overlay').classList.remove('show');
  S.inQuestion = false; S.winFrom = S.log.samples.length; S.poseRun = null; // don't smooth across the pause
  S.lastProbeEndVt = at;
  M.play();
  setTimeout(() => { S.autoPause = false; }, 1500);
}

// Run 6: a probe started by the tracker. Called when the attention state has read "off the video" for TRIGGER.HOLD_S.
// The kind is the one used least so far, so eyes and ears stay balanced. A check-in follows straight after.
async function runTriggered(offS, state) {
  S.inTrigger = true;
  S.trigN = (S.trigN || 0) + 1;
  const n = S.trigN, kinds = CONFIG.APROBES.TYPES.filter((k) => SLOW_KINDS.has(k));
  const used = (k) => [...S.aResults].filter((r) => r.kind === k && r.trigger === 'state').length;
  const least = Math.min(...kinds.map(used));
  const pick = kinds.filter((k) => used(k) === least);
  const kind = pick[Math.floor(Math.random() * pick.length)];
  const item = { id: `t${n}`, kind, t: r3(M.time()), pair: `tc${n}`, trigger: 'state', trigger_off_s: r3(offS), trigger_state: state };
  logEvent('trigger', state, { id: item.id, kind, off_s: item.trigger_off_s, video_t: item.t });
  const rec = await runAProbe(item);
  if (rec && !S.finished) await askCheckin({ id: `tc${n}`, t: r3(M.time()), trigger: 'state' }, 'Check-in');
  S.offSince = null;
  S.inTrigger = false;
}

// ---------------- attention probes: star, beep, blur ----------------
// About once a minute something small happens. An attentive student notices and answers: glances at the star,
// glances at the ring after a beep, or presses B when the video blurs. The report checks whether the answers drop
// when the person says their mind was somewhere else, and compares the glances with how often gaze lands there by chance.

const APROBE_NAMES = { star: 'Star', beep: 'Beep', blur: 'Blur', vfade: 'Sound fade', sblur: 'Slow blur', vtext: 'On-screen "Press S"', atext: 'Spoken "press S"' };
const SLOW_KINDS = new Set(['vfade', 'sblur', 'vtext', 'atext']); // Run 5-6: slow changes answered with S
const CHANNEL = { vfade: 'ears', atext: 'ears', sblur: 'eyes', vtext: 'eyes' }; // Run 6: which sense each probe tests
const CHANNEL_NAMES = { ears: 'Ears (sound)', eyes: 'Eyes (picture)' };
const SLOW_WHAT = { vfade: 'the sound fading', sblur: 'the picture getting blurry', vtext: 'the words "Press S" on the video', atext: 'the voice saying "press S"' };
const SLOW_MISSED = { vfade: 'the sound slowly faded out', sblur: 'the picture slowly went blurry', vtext: 'the words "Press S" slowly appeared on the video', atext: 'a voice quietly said "press S" a few times' };
const hasSlow = () => CONFIG.APROBES.TYPES.some((k) => SLOW_KINDS.has(k));
const hasGazeProbes = () => CONFIG.APROBES.TYPES.some((k) => k === 'star' || k === 'beep' || k === 'blur');
const CORNER_NAMES = { tr: 'right side, upper', mr: 'right side, middle', br: 'right side, lower', ml: 'ring, left side' };

// How long after the onset each kind needs before the next thing may start.
const aSpan = (kind) => (SLOW_KINDS.has(kind) ? CONFIG.APROBES.SLOW.RAMP_S + CONFIG.APROBES.SLOW.HOLD_S
  : kind === 'blur' ? CONFIG.APROBES.KEY_WINDOW_S : Math.max(CONFIG.APROBES.STAR_S, CONFIG.APROBES.GAZE_WINDOW_S));

// Each check-in (every other one when PAIR_ALL is off) gets a probe just before it, so its answer is about the moment of the probe.
// The rest are spread through the lecture, a little randomly, clear of questions, accuracy checks and the other check-ins.
// The star appears to the right of the video, at one of three heights; the ring a beep points to sits to its left.
function aprobePlan(duration, questionTimes = [], checkTimes = [], thought = [], rand = Math.random, start = CONFIG.APROBES.START_S) {
  const A = CONFIG.APROBES, d = duration || 0;
  if (d < 90 || !A.TYPES.length) return [];
  const n = Math.max(A.TYPES.length, Math.round(d / A.EVERY_S));
  const span = Math.max(...A.TYPES.map(aSpan)), lead = span + A.PAIR_GAP_S;
  const clear = (t, b) => b <= t - A.CLEAR_S || b >= t + Math.max(A.CLEAR_S, span + 5); // before it, or after it has ended
  const chosen = [];
  thought.forEach((p, i) => { if ((A.PAIR_ALL || i % 2 === 0) && p.t - lead >= start) chosen.push({ t: p.t - lead, pair: p.id }); });
  const busy = [...questionTimes, ...checkTimes];
  const unpaired = thought.filter((p) => !chosen.some((c) => c.pair === p.id)).map((p) => p.t);
  const ok = (t) => t >= start && t <= d - A.END_S
    && busy.every((b) => clear(t, b))
    && unpaired.every((b) => clear(t, b))
    && chosen.every((c) => Math.abs(t - c.t) >= A.MIN_GAP_S);
  // Fill the biggest empty stretch each time (with a little randomness), so probes cover the whole lecture.
  while (chosen.length < n) {
    let best = null, bestScore = -Infinity;
    for (let t = start; t <= d - A.END_S; t += 3) {
      if (!ok(t)) continue;
      const room = Math.min(t, d - t, ...chosen.map((c) => Math.abs(t - c.t)));
      const score = room + rand() * A.JITTER_S;
      if (score > bestScore) { bestScore = score; best = t; }
    }
    if (best == null) break; // no room left
    chosen.push({ t: best, pair: null });
  }
  chosen.sort((a, b) => a.t - b.t);
  const kinds = []; // each kind about equally often, in a shuffled order
  while (kinds.length < chosen.length) shuffledWith(A.TYPES.length, rand).forEach((k) => kinds.push(A.TYPES[k]));
  const corners = ['tr', 'mr', 'br']; let lastCorner = null;
  return chosen.map((c, i) => {
    const kind = kinds[i];
    let corner = null;
    if (kind === 'star') { const opts = corners.filter((x) => x !== lastCorner); corner = opts[Math.floor(rand() * opts.length)]; lastCorner = corner; }
    return { id: `a${i + 1}`, t: c.t, kind, corner, pair: c.pair };
  });
}

function shuffledWith(n, rand) {
  const a = [...Array(n).keys()];
  for (let i = n - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}

// Where a target sits on the screen, in page pixels. First letter: t / m / b (height), second: l / r (side).
// 'ml' is the ring for the beep.
// With margins beside the video (at least 6% of the screen width each), the targets sit in the middle of them;
// otherwise just inside the video's edges.
function probeTarget(corner, rect = S.videoRect) {
  if (!rect || !corner) return null;
  const A = CONFIG.APROBES, ix = rect.width * A.INSET_X, iy = rect.height * A.INSET_Y;
  const W = S.screen ? S.screen.w : window.innerWidth, right = rect.left + rect.width;
  const y = corner[0] === 't' ? rect.top + iy : corner[0] === 'm' ? rect.top + rect.height / 2 : rect.top + rect.height - iy;
  if (rect.left >= 0.06 * W && W - right >= 0.06 * W) return { x: corner[1] === 'l' ? rect.left / 2 : right + (W - right) / 2, y };
  return { x: corner[1] === 'l' ? rect.left + ix : right - ix, y };
}

function placeRing() {
  const ring = $('ap-ring'), t = probeTarget('ml'); if (!ring || !t) return;
  const size = Math.round(window.innerHeight * 0.035);
  Object.assign(ring.style, { width: `${size}px`, height: `${size}px`, left: `${t.x - size / 2}px`, top: `${t.y - size / 2}px` });
}

// Fades are driven here rather than by CSS, so the star looks the same for everyone,
// including people whose system asks for reduced motion (the fade is the stimulus, not decoration).
function fadeTo(el, to, ms) {
  return new Promise((res) => {
    const from = Number(el.style.opacity || 0), t0 = performance.now();
    const step = (now) => { const k = Math.min(1, (now - t0) / ms); el.style.opacity = String(from + (to - from) * k); if (k < 1 && el.isConnected) requestAnimationFrame(step); else res(); };
    requestAnimationFrame(step);
  });
}

function beep() {
  const A = CONFIG.APROBES, ac = S.audio; if (!ac) return false;
  try {
    const t0 = ac.currentTime + 0.01, o = ac.createOscillator(), g = ac.createGain();
    o.type = 'sine'; o.frequency.value = A.BEEP_HZ;
    g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(A.BEEP_GAIN, t0 + 0.01);
    g.gain.setValueAtTime(A.BEEP_GAIN, t0 + A.BEEP_S - 0.03); g.gain.linearRampToValueAtTime(0, t0 + A.BEEP_S); // soft edges, so it doesn't click
    o.connect(g).connect(ac.destination); o.start(t0); o.stop(t0 + A.BEEP_S + 0.02);
    return true;
  } catch { return false; }
}

async function runAProbe(item, practice = false) {
  const A = CONFIG.APROBES;
  S.inAProbe = true;
  const corner = item.kind === 'beep' ? 'ml' : item.kind === 'star' ? item.corner : null;
  const target = corner ? probeTarget(corner) : null;
  if (corner && !target) { S.inAProbe = false; return null; } // the video area isn't laid out yet
  const onset = Date.now();
  const rec = {
    id: item.id, kind: item.kind, practice, planned_t: item.t ?? null, pair: item.pair ?? null, corner,
    onset_ms: onset, onset_video_t: r3(M.time()), playing_at_onset: M.playing(),
    target: target ? { x: Math.round(target.x), y: Math.round(target.y) } : null,
    rect: S.videoRect, screen: S.screen, star_px: null, sound: null, key_rt_ms: null, warmup: !!item.warmup,
    trigger: item.warmup ? 'warmup' : item.trigger || 'schedule', trigger_off_s: item.trigger_off_s ?? null, trigger_state: item.trigger_state ?? null,
  };
  const slow = SLOW_KINDS.has(item.kind);
  // Gaze for slow probes is in the samples table already (up to 30 s each would make the event very large).
  S.aCollect = slow ? null : S.gazeBuf.slice(); // the second before the onset, then everything until the window closes
  if (slow) {
    await runSlow(item, rec);
  } else if (item.kind === 'star') {
    const el = $('ap-star'), size = Math.round(window.innerHeight * A.STAR_SIZE);
    rec.star_px = size;
    Object.assign(el.style, { width: `${size}px`, height: `${size}px`, left: `${target.x - size / 2}px`, top: `${target.y - size / 2}px`, opacity: '0', display: 'block' });
    await fadeTo(el, 1, A.FADE_S * 1000);
    await sleep(Math.max(0, A.STAR_S * 1000 - (Date.now() - onset) - 300));
    await fadeTo(el, 0, 300);
    el.style.display = 'none';
    await sleep(Math.max(0, A.GAZE_WINDOW_S * 1000 - (Date.now() - onset)));
  } else if (item.kind === 'beep') {
    rec.sound = beep();
    await sleep(A.GAZE_WINDOW_S * 1000);
  } else if (item.kind === 'blur') {
    S.blurOpen = { rec, onHit: null };
    const host = $('yt-host');
    host.style.filter = `blur(${A.BLUR_PX}px)`;
    await sleep(A.BLUR_S * 1000);
    host.style.filter = '';
    await sleep(Math.max(0, A.KEY_WINDOW_S * 1000 - (Date.now() - onset)));
    S.blurOpen = null;
  }
  if (!slow) rec.raw = (S.aCollect || []).map(([t, x, y]) => [t - onset, x, y]); // every WebGazer point, time relative to the onset
  S.aCollect = null;
  (practice ? S.aPractice : S.aResults).push(rec);
  logEvent('attention_probe', item.kind, rec);
  S.inAProbe = false;
  if (!practice) S.lastProbeEndVt = r3(M.time());
  // A slow probe can end any time between a few seconds and 30 s after it starts, so its check-in is moved to just after it
  // ends: the question is then about the moment you noticed (or didn't), not about whatever came after.
  if (slow && item.pair && !practice) {
    const p = S.probes.find((q) => q.id === item.pair);
    if (p) { if (p.planned_t == null) p.planned_t = p.t; p.t = r3(M.time() + CONFIG.APROBES.PAIR_GAP_S); }
  }
  return rec;
}

// Run 5-6: a slow change, a little stronger every 100 ms, until S is pressed (then it goes straight back) or 30 s pass.
//   vfade: the lecture's volume falls 100% -> 0%.    sblur: the picture blurs 0 -> 8 px.
//   vtext: the words "Press S" fade in on the video.  atext: a voice says "press S" every few seconds, louder each time.
// Records the reaction time, how far the change had gone, and (Run 6) where the eyes were while it ran.
function runSlow(item, rec) {
  const L = CONFIG.APROBES.SLOW, host = $('yt-host'), ramp = L.RAMP_S * 1000, total = (L.RAMP_S + L.HOLD_S) * 1000;
  const kind = item.kind;
  rec.channel = CHANNEL[kind] || null;
  let v0 = null, apply, restore, levelAt;
  if (kind === 'vfade') {
    v0 = M.volume(); rec.start_volume = v0; rec.muted = M.muted();
    if (rec.muted || !(v0 > 0)) { rec.skipped = 'sound_off'; return Promise.resolve(); } // nothing to fade: not counted
    const dB = CONFIG.APROBES.SLOW.FADE_DB;
    levelAt = (k) => (k >= 1 ? 0 : Math.round(v0 * Math.pow(10, (-dB * k) / 20))); // steady loudness drop, silent at the end
    apply = (lv) => M.setVolume(lv); restore = () => M.setVolume(v0);
  } else if (kind === 'sblur') {
    levelAt = (k) => r3(L.BLUR_MAX_PX * k); apply = (lv) => { host.style.filter = lv > 0 ? `blur(${lv}px)` : ''; }; restore = () => { host.style.filter = ''; };
  } else if (kind === 'vtext') {
    const el = $('ap-text'), rect = S.videoRect;
    if (!el || !rect) { rec.skipped = 'no_layout'; return Promise.resolve(); }
    const size = Math.round(window.innerHeight * L.TEXT_SIZE);
    const corner = ['tl', 'tr', 'bl', 'br'][Math.floor(Math.random() * 4)];
    rec.corner = corner;
    el.style.fontSize = `${size}px`; el.style.opacity = '0'; el.style.display = 'block';
    const w = el.offsetWidth, h = el.offsetHeight;
    const x = corner[1] === 'l' ? rect.left + rect.width * L.TEXT_INSET : rect.left + rect.width * (1 - L.TEXT_INSET) - w;
    const y = corner[0] === 't' ? rect.top + rect.height * L.TEXT_INSET : rect.top + rect.height * (1 - L.TEXT_INSET) - h;
    el.style.left = `${Math.round(x)}px`; el.style.top = `${Math.round(y)}px`;
    rec.target = { x: Math.round(x + w / 2), y: Math.round(y + h / 2) };
    levelAt = (k) => r3(k); apply = (lv) => { el.style.opacity = String(lv); }; restore = () => { el.style.opacity = '0'; el.style.display = 'none'; };
  } else if (kind === 'atext') {
    const tts = window.speechSynthesis;
    if (!tts || typeof SpeechSynthesisUtterance === 'undefined') { rec.skipped = 'no_speech'; return Promise.resolve(); }
    if (M.muted() || !(M.volume() > 0)) { rec.skipped = 'sound_off'; return Promise.resolve(); }
    let lastSay = -Infinity; rec.spoken = [];
    levelAt = (k) => r3(Math.max(L.SPEAK_MIN_VOL, k));
    apply = () => {}; // the voice is spoken in step() below, on its own beat
    restore = () => { try { tts.cancel(); } catch { /* ignore */ } };
    rec._say = (el, lv) => {
      if (el - lastSay < L.SPEAK_EVERY_S * 1000) return;
      lastSay = el;
      const u = new SpeechSynthesisUtterance(L.SPEAK_TEXT);
      u.volume = lv; u.rate = 1; u.lang = 'en-US';
      try { tts.speak(u); rec.spoken.push([el, lv]); } catch { /* ignore */ }
    };
  } else { return Promise.resolve(); }
  return new Promise((resolve) => {
    const t0 = rec.onset_ms;
    let cur = null, iv = null, done = false;
    const end = (how) => {
      if (done) return; done = true;
      clearInterval(iv); S.slowOpen = null; restore();
      rec.ended = how; rec.duration_ms = Date.now() - t0;
      rec.gaze = probeGaze(t0, Date.now(), rec.key_rt_ms != null ? t0 + rec.key_rt_ms : null);
      delete rec._say;
      resolve();
    };
    S.slowOpen = {
      rec, restore,
      hit() {
        const el = Date.now() - t0;
        rec.key_rt_ms = el;
        rec.change_at_press = r3(Math.min(1, el / ramp)); // 0.25 = a quarter of the way
        rec.level_at_press = cur;                          // volume (0-100), blur px, text opacity (0-1) or voice volume (0-1)
        end('pressed');
      },
    };
    const step = () => {
      const el = Date.now() - t0;
      if (el >= total) { end('missed'); return; }
      const lv = levelAt(Math.min(1, el / ramp));
      if (lv !== cur) { cur = lv; apply(lv); }
      if (rec._say) rec._say(el, lv);
      if (!M.playing()) rec.paused_during = true;
    };
    iv = setInterval(step, L.STEP_MS);
    step();
  });
}

// Run 6: where the eyes and head were while a probe ran (from the 10-per-second samples): share of rows with gaze on the
// video, share in each attention state, and the state at the onset and at the press. This is what lets a missed sound
// probe be told apart from a missed picture probe when the eyes were away.
function probeGaze(t0, t1, tPress) {
  const rows = S.log.samples.filter((r) => r.t_ms >= t0 && r.t_ms <= t1);
  const upto = tPress ? rows.filter((r) => r.t_ms <= tPress) : rows;
  const withGaze = upto.filter((r) => r.on_video != null);
  const states = {};
  upto.forEach((r) => { if (r.state) states[r.state] = (states[r.state] || 0) + 1; });
  const n = upto.length || 1;
  Object.keys(states).forEach((k) => { states[k] = r3(states[k] / n); });
  const off = new Set(CONFIG.APROBES.TRIGGER.OFF_STATES);
  const before = S.log.samples.filter((r) => r.t_ms < t0 && r.t_ms >= t0 - 1500);
  const at = (arr) => (arr.length ? arr[arr.length - 1].state : null);
  return {
    rows: upto.length,
    on_video_frac: withGaze.length ? r3(withGaze.filter((r) => r.on_video).length / withGaze.length) : null,
    off_frac: upto.length ? r3(upto.filter((r) => off.has(r.state)).length / upto.length) : null,
    states, state_at_onset: at(before) || at(rows.slice(0, 1)), state_at_press: tPress ? at(upto) : null,
  };
}

function pressS() {
  const o = S.slowOpen;
  logEvent('probe_key', 's', { during_probe: !!o, probe_id: o ? o.rec.id : null, kind: o ? o.rec.kind : null, warmup: !!(o && o.rec.warmup), rt_ms: o ? Date.now() - o.rec.onset_ms : null });
  if (o) o.hit();
}

// Run 5 warm-up, after recalibration: 4 announced probes, 2 of each, while the lecture plays. Because you are watching
// out for them, these reaction times are your "attentive" speed; each later probe is compared with them.
async function runWarmup() {
  S.inWarmup = true;
  const L = CONFIG.APROBES.SLOW, ban = $('ap-banner');
  const say = (t) => { ban.textContent = t; ban.classList.add('show'); };
  const hide = () => ban.classList.remove('show');
  const kinds = CONFIG.APROBES.TYPES.filter((k) => SLOW_KINDS.has(k));
  const order = []; while (order.length < L.WARMUP_N) shuffledWith(kinds.length, Math.random).forEach((k) => order.push(kinds[k]));
  const plan = order.slice(0, L.WARMUP_N);
  logEvent('warmup_start', null, { kinds: plan });
  say(`Warm-up: in the next few minutes the four slow changes will each happen twice (${plan.length} in all): the sound fading, the picture blurring, the words "Press S" appearing, and a quiet voice saying "press S". Watch and listen out for them and press S the moment you notice. Keep following the lecture.`);
  await sleep(7000); hide();
  const recs = [];
  for (const [i, kind] of plan.entries()) {
    const [g0, g1] = L.WARMUP_GAP_S;
    await sleep((g0 + Math.random() * (g1 - g0)) * 1000);
    while (S.finished || !M.playing() || S.inCheck || S.inQuestion) { if (S.finished) return; await sleep(250); }
    const rec = await runAProbe({ id: `w${i + 1}`, kind, warmup: true }, true);
    if (!rec) continue;
    recs.push(rec);
    say(rec.skipped ? 'The video was muted, so the sound could not fade. Turn the sound back on.'
      : rec.key_rt_ms != null ? `Noticed after ${(rec.key_rt_ms / 1000).toFixed(1)} s.` : 'No S press reached the app that time. Press S as soon as you notice the change.');
    await sleep(2500); hide();
  }
  say('Warm-up done. From now on the changes come without warning, about once every minute or two. Keep pressing S when you notice one.');
  await sleep(5000); hide();
  logEvent('warmup_end', null, { rts: recs.map((r) => ({ id: r.id, kind: r.kind, rt_ms: r.key_rt_ms, skipped: r.skipped || null })) });
  S.inWarmup = false;
}

// If the session ends while a probe is showing, put everything back.
function stopAProbe() {
  if (S.slowOpen) { try { S.slowOpen.restore(); } catch { /* ignore */ } S.slowOpen = null; }
  const el = $('ap-star'); if (el) el.style.display = 'none';
  const tx = $('ap-text'); if (tx) { tx.style.display = 'none'; tx.style.opacity = '0'; }
  try { window.speechSynthesis && window.speechSynthesis.cancel(); } catch { /* ignore */ }
  const host = $('yt-host'); if (host) host.style.filter = '';
  S.blurOpen = null; S.aCollect = null; S.inAProbe = false;
  $('ap-ring').classList.remove('show'); $('ap-banner').classList.remove('show');
}

function pressB() {
  const o = S.blurOpen, now = Date.now();
  const during = !!(o && now - o.rec.onset_ms <= CONFIG.APROBES.KEY_WINDOW_S * 1000);
  if (during && o.rec.key_rt_ms == null) o.rec.key_rt_ms = now - o.rec.onset_ms;
  logEvent('probe_key', 'b', { during_blur: during, probe_id: during ? o.rec.id : null, practice: !!(during && o.rec.practice) });
  if (during && o.onHit) o.onHit();
}

// Before the lecture: what the three signals are, then one of each to try.
async function runPractice() {
  S.inPractice = true;
  const intro = showChoices('Before the lecture', 'Three small signals will show up during the lecture', ['Try them now'], '');
  $('q-note').innerHTML = `<ul class="aplist">
      <li><b>A star</b> beside the video, on the right. Glance at it.</li>
      <li><b>A beep.</b> Glance at the small ring beside the video, on the left.</li>
      <li><b>The video goes blurry</b> for a moment. Press <kbd>B</kbd>.</li>
    </ul>
    <p>About one a minute. You don't need to look out for them: watch the lecture as you normally would, and answer when you notice one. Nothing is graded, and missing some is expected. Turn your sound on for the beep.</p>`;
  await intro;
  $('q-overlay').classList.remove('show');
  const ban = $('ap-banner'), say = (t) => { ban.textContent = t; ban.classList.add('show'); };
  const steps = [
    { kind: 'star', corner: 'mr', text: 'Practice 1 of 3. A star will appear beside the video, on the right. Glance at it.' },
    { kind: 'beep', text: 'Practice 2 of 3. Listen for a beep, then glance at the small ring beside the video, on the left.' },
    { kind: 'blur', text: 'Practice 3 of 3. The video will go blurry for a moment. Press B when you see it.' },
  ];
  let blurRec = null;
  for (const [i, st] of steps.entries()) {
    say(st.text);
    await sleep(2500);
    const rec = await runAProbe({ id: `practice${i + 1}`, ...st }, true);
    if (st.kind === 'blur' && rec) blurRec = rec;
    await sleep(700);
  }
  say(blurRec && blurRec.key_rt_ms != null ? 'Done. That is all three.' : 'Done. No B press reached the app, so during the lecture press B as soon as the video looks blurry.');
  await sleep(2200);
  ban.classList.remove('show');
  if (!S.audio) toast("This browser didn't allow sound, so the beeps can't play. Stars and blurs still work.");
  await showChoices('Ready', 'Start the lecture', ['Start'], 'Watch the way you normally would. Glance at a star (right of the video) or at the ring (left of the video) after a beep, and press B when the video blurs.');
  $('q-overlay').classList.remove('show');
  S.inPractice = false;
}

// Run 5: explain the two slow changes before the lecture. They are tried for real in the warm-up after recalibration,
// because a sound fade needs the lecture playing.
async function slowIntro() {
  S.inPractice = true;
  const intro = showChoices('Before the lecture', 'Four slow changes will happen during the lecture', ['Got it'], '');
  $('q-note').innerHTML = `<ul class="aplist">
      <li><b>The sound slowly fades out.</b> Press <kbd>S</kbd> as soon as you notice, and it comes straight back.</li>
      <li><b>The picture slowly gets blurry.</b> Press <kbd>S</kbd> as soon as you notice, and it clears.</li>
      <li><b>The words "Press S" slowly appear</b> in a corner of the video, without any sound. Press <kbd>S</kbd> when you see them.</li>
      <li><b>A quiet voice says "press S"</b>, a little louder every few seconds, while the picture stays the same. Press <kbd>S</kbd> when you hear it.</li>
    </ul>
    <p>All four start very gently, so there's no exact moment to catch. Press when <i>you</i> notice. About one every two minutes. After the first minute there is a short warm-up where you watch out for them; after that, just watch the lecture as you normally would. Missing some is expected and nothing is graded. Keep the sound on, at a level you can hear comfortably, and don't change it during the lecture.</p>`;
  await intro;
  $('q-overlay').classList.remove('show');
  if (M.muted()) M.unmute();
  if (!(M.volume() > 0)) M.setVolume(100);
  S.inPractice = false;
}

// Click calibration in the posture you're watching in: a 3 x 3 grid, CLICKS clicks per circle, feeding both trackers.
function clickGrid(host, clicks, why) {
  return new Promise((resolve) => {
    host.innerHTML = '';
    const pts = []; CAL_POS.forEach((y) => CAL_POS.forEach((x) => pts.push([x, y])));
    const order = [0, 1, 2, 5, 4, 3, 6, 7, 8];
    const els = []; let done = 0, nextIdx = 0;
    const markNext = () => { els.forEach((e) => e.classList.remove('next')); const e = els[order[nextIdx]]; if (e) e.classList.add('next'); };
    pts.forEach(([x, y], i) => {
      const b = document.createElement('button');
      b.className = 'target'; b.type = 'button'; b.style.left = `${x}%`; b.style.top = `${y}%`;
      b.setAttribute('aria-label', `Calibration point, ${x}% across and ${y}% down`);
      b.innerHTML = '<span class="fill"></span>';
      let n = 0;
      b.onclick = () => {
        const r = b.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2;
        webgazer.recordScreenPosition(cx, cy, 'click');
        n++;
        if (n === Math.min(clicks, CONFIG.WET.CALIB_ON_CLICK)) wetCalib(cx, cy, why);
        b.querySelector('.fill').style.transform = `scale(${n / clicks})`;
        if (n >= clicks) {
          b.classList.add('done'); b.disabled = true; done++;
          while (nextIdx < 9 && els[order[nextIdx]].classList.contains('done')) nextIdx++;
          markNext();
          if (done === 9) { host.innerHTML = ''; resolve(); }
        }
      };
      els[i] = b; host.appendChild(b);
    });
    markNext();
  });
}

async function runRecalibration() {
  S.inCheck = true; S.autoPause = true;
  M.pause();
  const title = $('chk-title'), note = $('chk-note');
  title.textContent = 'Recalibrate, sitting just as you are';
  note.textContent = `Don't sit up or lean in: stay exactly as you've been watching. Look at the ringed circle and click it ${CONFIG.RECAL.CLICKS} times, then go to the next.`;
  $('check-overlay').classList.add('show');
  const f = S.face || {};
  logEvent('recal_start', null, { pitch: f.pitch ?? null, yaw: f.yaw ?? null, face_dist: f.face_dist ?? null, baseline_pitch: S.baseline ? S.baseline.pitch : null });
  await clickGrid($('chk-points'), CONFIG.RECAL.CLICKS, 'posture_recalibration');
  title.textContent = 'Quick accuracy check';
  note.textContent = 'Look at each dot until it moves. The lecture continues afterwards.';
  await sleep(500);
  const row = await runValidation('recal');
  logEvent('recal_end', null, { mean_error_px: row.mean_error_px });
  $('check-overlay').classList.remove('show');
  S.inCheck = false;
  S.winFrom = S.log.samples.length;
  S.poseRun = null;
  M.play();
  setTimeout(() => { S.autoPause = false; }, 1500);
}

async function runDriftCheck() {
  S.inCheck = true; S.autoPause = true;
  M.pause();
  $('check-overlay').classList.add('show');
  logEvent('drift_check_start');
  await sleep(600);
  const row = await runValidation('drift');
  logEvent('drift_check_end', null, { mean_error_px: row.mean_error_px });
  $('check-overlay').classList.remove('show');
  S.inCheck = false;
  S.winFrom = S.log.samples.length; // don't smooth across the pause
  S.poseRun = null;
  M.play();
  setTimeout(() => { S.autoPause = false; }, 1500);
}

function onKey(e) {
  if (S.phase !== 'watch' || S.inCheck || S.inQuestion || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'b') { e.preventDefault(); pressB(); return; }  // works in both watching modes
  if (k === 's') { e.preventDefault(); pressS(); return; }  // Run 5: the sound is fading or the picture is blurring
  if (S.inPractice) return;
  const mark = MARKS.find((m) => m.key === k);
  if (S.zRec && (k === '1' || k === '2' || k === '3')) { e.preventDefault(); answerZ(Number(k)); }
  else if (k === 'z') { e.preventDefault(); catchZone(); }
  else if (mark) { if (!S.natural || mark.id === 'yawn') { e.preventDefault(); toggleMark(mark.id); } }   // in natural mode only the yawn key works
  else if (k === ' ') { e.preventDefault(); togglePlay(); }
  else if (k === 'g') { webgazer.showPredictionPoints(!webgazer.params.showGazeDot); logEvent('gaze_dot', null, { on: webgazer.params.showGazeDot }); }
  else if (k === 'f') { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {}); }
  else if (k === 'd') { S.liveOn = !S.liveOn; $('live-mini').classList.toggle('show', S.liveOn); }
  else if (k === 'v') { togglePreview(); }
  else if (k === '?' || k === '/' || k === 'h') { $('keys').classList.toggle('show'); }
  else if (k === 'e') { endSession(); }
}

function togglePlay() { if (S.inPractice) return; M.playing() ? M.pause() : M.play(); }

let previewOn = false;
function togglePreview() {
  previewOn = !previewOn;
  if (previewOn) { webgazer.setVideoViewerSize(200, 150); }
  webgazer.showVideoPreview(previewOn);
}

function endSession() {
  if (confirm('End the session now? You can’t resume it.')) { logEvent('ended_early'); finish(); }
}

function renderSave() {
  const el = $('vsave'); if (!el) return;
  if (!up.enabled) { el.textContent = `${S.log.samples.length.toLocaleString()} rows recorded`; el.className = ''; return; }
  const p = up.pending();
  el.className = up.lastError ? 'bad' : '';
  el.textContent = up.lastError ? 'Not saving, will retry' : `${up.sent.samples.toLocaleString()} rows saved${p > 60 ? `, ${p.toLocaleString()} waiting` : ''}`;
}

// ---------------- live signals ----------------
const meter = (v) => `<span class="meter"><i style="width:${Math.round(Math.min(1, Math.max(0, v ?? 0)) * 100)}%"></i></span>`;

function liveHTML(s) {
  const num = (v, d = 0, unit = '') => (v == null ? '–' : `${(+v).toFixed(d)}${unit}`);
  const row = (k, v, extra = '<span></span>') => `<div class="lrow"><span>${k}</span><b>${v}</b>${extra}</div>`;
  const st = STATES[s.state];
  return `
    <h3>Live signals</h3>
    <p class="small muted">This is the data being recorded, five times a second.</p>
    <div class="reading" style="--c:${st ? st.color : '#C9D6C4'}"><i></i>${st ? st.name : 'Waiting for your face'}</div>
    <div class="lgroup">Gaze</div>
    ${row('Position', s.gaze_x == null ? 'none yet' : `${s.gaze_x}, ${s.gaze_y}`)}
    ${row('On the video', s.on_video == null ? '–' : s.on_video ? 'yes' : 'no')}
    <div class="lgroup">Head</div>
    ${row('Turn (yaw)', num(s.yaw, 0, '°'))}
    ${row('Tilt (pitch)', num(s.pitch, 0, '°'))}
    ${row('Roll', num(s.roll, 0, '°'))}
    <div class="lgroup">Face</div>
    ${row('Face found', s.face == null ? '–' : s.face ? 'yes' : 'no')}
    ${row('Frown (brows down)', num(s.brow_down, 2), meter(s.brow_down))}
    ${row('Blink', num(s.blink, 2), meter(s.blink))}
    ${row('Mouth frown', num(s.mouth_frown, 2), meter(s.mouth_frown))}
    ${row('Jaw open', num(s.jaw_open, 2), meter(s.jaw_open))}
    ${S.mpReady ? '' : '<p class="hint">Face analysis is off, so only gaze and basic head pose are available.</p>'}`;
}

function updateLive() {
  const ph = S.phase;
  const faceNow = S.mpReady ? (Date.now() - S.face.t < 800 ? S.face.present : false) : null;
  if (ph === 'position') {
    const c = $('pos-chip');
    if (faceNow == null) { c.textContent = 'Face analysis is off. Use the green box as your guide.'; c.className = ''; }
    else { c.textContent = faceNow ? 'Face found' : 'No face found yet'; c.className = faceNow ? '' : 'bad'; }
  } else if (ph === 'calibrate') {
    const c = $('cal-face');
    if (faceNow == null) c.className = 'face-chip';
    else { c.textContent = faceNow ? 'Face tracked' : 'Face not found'; c.className = `face-chip show${faceNow ? '' : ' bad'}`; }
  }
  const target = ph === 'result' ? $('live-result') : (ph === 'watch' && S.liveOn ? $('live-mini') : null);
  if (!target) return;
  target.innerHTML = liveHTML(buildSample(Date.now(), { playing: true }));
}

// ---------------- optional webcam recording (stays on this device) ----------------
const REC = { mr: null, chunks: [], mime: '', downloaded: false };
function startRec() {
  return; // study build: the webcam is never recorded; video frames stay in memory for tracking only

  const v = document.getElementById('webgazerVideoFeed');
  const stream = v && v.srcObject;
  if (!stream || typeof MediaRecorder === 'undefined') { toast("This browser can't record the webcam, so only the numbers are saved."); return; }
  const mime = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find((m) => MediaRecorder.isTypeSupported(m));
  try { REC.mr = new MediaRecorder(stream, { ...(mime ? { mimeType: mime } : {}), videoBitsPerSecond: 600000 }); } catch { return; }
  REC.chunks = []; REC.mime = REC.mr.mimeType || mime || 'video/webm';
  REC.mr.ondataavailable = (e) => { if (e.data && e.data.size) REC.chunks.push(e.data); };
  REC.mr.start(2000);
  logEvent('webcam_recording', null, { start: true, mime: REC.mime });
}
function stopRec() {
  return new Promise((res) => {
    if (!REC.mr || REC.mr.state === 'inactive') { res(); return; }
    REC.mr.onstop = () => res(); REC.mr.stop();
  });
}

// ---------------- finish + analysis ----------------
async function finish(reason = 'early') {
  if (S.finished) return;
  S.finished = true;
  stopAProbe();
  for (const lab of [...S.labels]) { S.labels.delete(lab); logEvent('label_end', lab, { auto: true }); }
  M.pause();
  document.removeEventListener('keydown', onKey);
  S.inQuestion = false; $('q-overlay').classList.remove('show'); hideZbar(); yawnBadge(false);
  if (reason === 'ended' && CONFIG.FINAL_CHECK && S.phase === 'watch') {
    S.inCheck = true;
    $('chk-note').textContent = 'Last one. Look at each dot until it moves, and then your report appears.';
    $('check-overlay').classList.add('show');
    logEvent('final_check_start');
    await sleep(600);
    try { const row = await runValidation('final'); logEvent('final_check_end', null, { mean_error_px: row.mean_error_px }); } catch { /* the report still works without it */ }
    $('check-overlay').classList.remove('show');
    S.inCheck = false;
  }
  S.timers.forEach(clearInterval);
  try { webgazer.pause(); webgazer.showPredictionPoints(false); webgazer.showVideoPreview(false); } catch { /* ignore */ }
  logEvent('session_end');
  await stopRec();
  if (document.fullscreenElement) { try { await document.exitFullscreen(); } catch { /* ignore */ } }
  S.log.summary = computeSummary();
  up.push('session_summaries', { session_id: S.sessionId, ended_at: new Date().toISOString(), summary: S.log.summary, blendshape_names: S.bsNames });
  setPhase('report');
  renderReport();
  S.timers.push(setInterval(() => up.flush(), 3000));
  await up.flush();
  renderReport();
  try { webgazer.stopVideo(); } catch { /* ignore */ }
  if (S.faceFrame) S.faceFrame.remove();
}

// Compare the yawns you marked (Y key) with the ones the app detected, and show what the signals did during each.
// A yawn is detected when the jaw-open score stays above 0.5 for 1.2 s. A hand over the mouth can break that.
// Finds wide jaw openings. Returns the full yawns and the possible short or covered ones, and for each short one whether
// the eyes also closed or squeezed to their own high level around it.
function detectYawns(fs) {
  const hz = CONFIG.SAMPLE_HZ, full = Math.round(CONFIG.YAWN_FULL_S * hz), short = Math.max(1, Math.round(CONFIG.YAWN_SHORT_S * hz)), brief = Math.max(1, Math.round(CONFIG.YAWN_BRIEF_S * hz));
  const pct = (arr, p) => { const a = arr.filter((v) => v != null).sort((x, y) => x - y); return a.length ? a[Math.min(a.length - 1, Math.floor(p * a.length))] : null; };
  const bHigh = pct(fs.map((r) => r.blink), CONFIG.YAWN_EYE_PCT), sHigh = pct(fs.map((r) => r.eye_squint), CONFIG.YAWN_EYE_PCT);
  const out = { full: [], short: [] }; let lastEnd = -99, i = 0;
  while (i < fs.length) {
    if (fs[i].jaw_open > CONFIG.YAWN_JAW) {
      let k = i;
      while (k + 1 < fs.length && fs[k + 1].jaw_open > CONFIG.YAWN_JAW && fs[k + 1].t_ms - fs[k].t_ms < 400) k++; // a pause breaks a run
      const n = k - i + 1, start = fs[i].video_t, end = fs[k].video_t;
      if (n >= brief && start - lastEnd > CONFIG.YAWN_MERGE_S) { // one yawn is counted once, even if the jaw flickers
        const near = fs.filter((r) => r.video_t >= start - CONFIG.YAWN_EYE_WINDOW_S && r.video_t <= end + CONFIG.YAWN_EYE_WINDOW_S);
        const eyes = near.some((r) => (bHigh != null && r.blink > bHigh) || (sHigh != null && r.eye_squint > sHigh));
        if (n >= full) { out.full.push({ t: start, d: n / hz }); lastEnd = end; }
        else if (n >= short || eyes) { out.short.push({ t: start, d: n / hz, eyes }); lastEnd = end; } // the briefest openings need the eyes to agree
      }
      i = k + 1;
    } else i++;
  }
  return out;
}

function summarizeYawns(found) {
  const fullTimes = found.full.map((y) => y.t), shortEvents = found.short;
  const intervals = []; let open = null;
  for (const e of S.log.events) {
    if (e.label !== 'yawn') continue;
    if (e.type === 'label_start') open = e.video_t;
    else if (e.type === 'label_end' && open != null) { intervals.push([open, e.video_t]); open = null; }
  }
  if (open != null) intervals.push([open, open + 3]);
  const near = (t, a, b) => t >= a - 2 && t <= b + 2;
  const items = intervals.map(([a, b]) => {
    const rows = S.log.samples.filter((r) => r.phase === 'watch' && r.playing && r.video_t >= a && r.video_t <= b);
    const around = S.log.samples.filter((r) => r.phase === 'watch' && r.playing && r.video_t >= a - 1 && r.video_t <= b + 1);
    const num = (arr, k) => arr.map((r) => r[k]).filter((v) => v != null);
    const maxOf = (arr, k) => { const v = num(arr, k); return v.length ? r3(Math.max(...v)) : null; };
    return {
      at: r3(a), length_s: r1(b - a), detected: fullTimes.some((t) => near(t, a, b)),
      short_found: !fullTimes.some((t) => near(t, a, b)) && shortEvents.some((e) => near(e.t, a, b)),
      short_eyes: !fullTimes.some((t) => near(t, a, b)) && shortEvents.some((e) => near(e.t, a, b) && e.eyes),
      max_jaw_open: maxOf(around, 'jaw_open'), max_blink: maxOf(around, 'blink'), max_eye_squint: maxOf(around, 'eye_squint'),
      face_lost: rows.length ? r3(rows.filter((r) => r.face === false).length / rows.length) : null,
      jaw_missing: rows.length ? r3(rows.filter((r) => r.jaw_open == null).length / rows.length) : null,
    };
  });
  return {
    marked: items.length, detected: items.filter((x) => x.detected).length,
    detected_short: items.filter((x) => x.short_found).length, detected_short_eyes: items.filter((x) => x.short_eyes).length,
    unmarked_detections: fullTimes.filter((t) => !intervals.some(([a, b]) => near(t, a, b))).length,
    unmarked_short: shortEvents.filter((e) => !intervals.some(([a, b]) => near(e.t, a, b))).length,
    unmarked_short_eyes: shortEvents.filter((e) => e.eyes && !intervals.some(([a, b]) => near(e.t, a, b))).length, items,
  };
}

// ---------------- "I just caught myself zoning out" (the Z key) ----------------
// Zoning out you notice yourself can be reported when it happens. (Zoning out you don't notice is what the check-ins are for.)
const AWAY_LABELS = { 1: 'a few seconds', 2: 'about half a minute', 3: 'a minute or more' };
const AWAY_S = { 1: 5, 2: 30, 3: 60 }; // rough length of the lapse for each answer

function applyNatural() {
  $('marks').style.display = S.natural ? 'none' : '';
  $('marks-title').textContent = S.natural ? `Watch the way you normally would.${S.askA && hasSlow() ? ' Press S when the sound fades or the picture blurs,' : ''} Press Z when you catch yourself zoning out, and Y at the start and end of a yawn.` : 'What are you doing? Press the key when you start, and again when you stop.';
  logEvent('mode', null, { natural: S.natural });
}

function catchZone() {
  if (S.finished || S.inQuestion || S.inCheck || !M.playing()) return;
  const rec = { id: `z${S.selfCatches.length + 1}`, pressed_at: r3(M.time()), away: null };
  S.selfCatches.push(rec);
  logEvent('self_caught', null, { id: rec.id, pressed_at: rec.pressed_at });
  S.zRec = rec; $('zbar').classList.add('show');
  clearTimeout(S.zTimer); S.zTimer = setTimeout(hideZbar, 6000); // the follow-up is optional: ignore it and it disappears
}

function answerZ(level) {
  const rec = S.zRec; if (!rec) return;
  rec.away = level;
  logEvent('self_caught_away', null, { id: rec.id, level, est_s: AWAY_S[level] });
  hideZbar();
}

function hideZbar() { clearTimeout(S.zTimer); S.zRec = null; $('zbar').classList.remove('show'); }

// For each press: how attentive the app thought you were during the stretch you said you were away.
function summarizeSelfCatches(ss) {
  const W = CONFIG.WEIGHTS;
  const items = S.selfCatches.map((z) => {
    const est = z.away ? AWAY_S[z.away] : 10; // no answer: assume about 10 s, as in earlier webcam studies
    const from = Math.max(0, z.pressed_at - est);
    const rows = ss.filter((x) => x.video_t >= from && x.video_t < z.pressed_at);
    const counts = {}; rows.forEach((x) => { counts[x.state] = (counts[x.state] || 0) + 1; });
    const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    const gz = rows.filter((x) => x.gaze_x != null);
    return { id: z.id, pressed_at: z.pressed_at, away: z.away, est_s: est, window_from: r3(from), window_to: z.pressed_at, offscreen: gz.length ? r3(gz.filter((x) => !gazeOnScreen(x)).length / gz.length) : null,
      attention: rows.length ? r3(rows.reduce((a, x) => a + (W[x.state] ?? 0), 0) / rows.length) : null, top_state: top ? top[0] : null };
  });
  const inLapse = (t) => items.some((i) => t >= i.window_from && t < i.window_to);
  const rest = ss.filter((x) => !inLapse(x.video_t));
  const vals = items.map((i) => i.attention).filter((v) => v != null);
  return {
    count: items.length, items,
    attention_during: vals.length ? r3(mean(vals)) : null,
    attention_rest: rest.length ? r3(rest.reduce((a, x) => a + (W[x.state] ?? 0), 0) / rest.length) : null,
  };
}

// For each check-in, what the app read in the 30 s before it, next to what the person said.
function summarizeProbes(ss) {
  const W = CONFIG.WEIGHTS;
  const items = S.pResults.map((r) => {
    const rows = ss.filter((x) => x.video_t >= r.window_from && x.video_t < r.window_to);
    const counts = {}; rows.forEach((x) => { counts[x.state] = (counts[x.state] || 0) + 1; });
    const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
    const last10 = rows.filter((x) => x.video_t >= r.window_to - 10);
    const gz = rows.filter((x) => x.gaze_x != null);
    return { ...r, offscreen: gz.length ? r3(gz.filter((x) => !gazeOnScreen(x)).length / gz.length) : null, attention_10: last10.length ? r3(last10.reduce((a, x) => a + (W[x.state] ?? 0), 0) / last10.length) : null,
      attention: rows.length ? r3(rows.reduce((a, x) => a + (W[x.state] ?? 0), 0) / rows.length) : null,
      focused: rows.length ? r3((counts.focused || 0) / rows.length) : null, top_state: top ? top[0] : null };
  });
  const on = items.filter((r) => r.answer === 'on_lecture'), off = items.filter((r) => r.answer === 'elsewhere');
  const avg = (a) => { const v = a.map((r) => r.attention).filter((x) => x != null); return v.length ? r3(mean(v)) : null; };
  return {
    planned: S.probes.length, asked: items.length, elsewhere: off.length, mixed: items.filter((r) => r.answer === 'mixed').length,
    aware: off.filter((r) => r.aware === true).length, unaware: off.filter((r) => r.aware === false).length,
    attention_on_lecture: avg(on), attention_elsewhere: avg(off), items,
  };
}

// Attention probes, scored from the recorded rows (10 per second).
// Star and beep are scored on HORIZONTAL position only: Run 1 showed the vertical estimate shifting by 400-900 px.
// Drift correction: each accuracy check gives a straight-line fit (true x from predicted x). A probe's gaze is corrected
// with the checks just before and after it, blended by time. With no check nearby the raw gaze is used.
// A "look" is HIT_RUN rows in a row inside a vertical band around the target's x, within GAZE_WINDOW_S of the onset.
// The band's half-width = 1.5 x the horizontal error left after correction, kept between 4% and 15% of the screen width.
// A probe whose gaze was already inside the band before the onset can't show a look, so it isn't scored.
// "Moved towards it": the gaze travelled at least half way, left or right, from where it was towards the target.
// Chance: the same rules applied to stretches with no probe on screen. A look only means something if it beats that.
// Blur: a B press within KEY_WINDOW_S. B presses at other times are counted as false alarms.
// src: 'wg' scores WebGazer's gaze, 'wet' scores WebEyeTrack's.
function fitCheckX(c, src = 'wg') {
  const mk = src === 'wet' ? 'wet_mean_x' : 'mean_x', rk = src === 'wet' ? 'wet_raw' : 'raw';
  const pts = (c.points || []).filter((p) => p[mk] != null && p.target_x != null);
  if (!pts.length) return null;
  const xs = pts.map((p) => p[mk]), ts = pts.map((p) => p.target_x);
  let a = mean(ts) - mean(xs), b = 1; // offset only, unless a slope fits sensibly
  if (pts.length >= 2) {
    const mx = mean(xs), mt = mean(ts), sxx = xs.reduce((s, x) => s + (x - mx) ** 2, 0);
    if (sxx > 0) {
      const bb = xs.reduce((s, x, i) => s + (x - mx) * (ts[i] - mt), 0) / sxx;
      if (bb >= 0.5 && bb <= 2) { b = bb; a = mt - bb * mx; }
    }
  }
  const raw = pts.flatMap((p) => (p[rk] || []).map(([x]) => Math.abs(a + b * x - p.target_x)));
  const rawErr = pts.flatMap((p) => (p[rk] || []).map(([x]) => Math.abs(x - p.target_x)));
  return { t: c.t_ms, a, b, resid: raw.length ? mean(raw) : null, xerr: rawErr.length ? mean(rawErr) : null };
}

function aprobeTools(useCorrection = true, src = 'wg') {
  const A = CONFIG.APROBES;
  const gx = (r) => (src === 'wet' ? r.wet_x : r.gaze_x);
  const Wpx = S.screen ? S.screen.w : window.innerWidth;
  const Hpx = S.screen ? S.screen.h : window.innerHeight;
  const diag = Math.hypot(Wpx, Hpx);
  const fitted = useCorrection ? S.log.checks.map((c) => fitCheckX(c, src)).filter(Boolean).sort((p, q) => p.t - q.t) : [];
  // A check whose left-right error is far larger than its neighbours' (someone looked away during it, say) would bend the
  // correction for every probe near it, so it is left out: more than twice the average of the checks just before and
  // after it, and more than 150 px. Steady drift doesn't double between checks a couple of minutes apart, so it stays in.
  const isOutlier = (m, i) => {
    if (m.xerr == null || m.xerr <= 150) return false;
    const nb = [fitted[i - 1], fitted[i + 1]].filter((q) => q && q.xerr != null).map((q) => q.xerr);
    return nb.length > 0 && m.xerr > 2 * mean(nb);
  };
  const flags = fitted.map(isOutlier);
  const models = fitted.filter((m, i) => !flags[i]), skipped = fitted.filter((m, i) => flags[i]).map((m) => m.t);
  const around = (t) => {
    let prev = null, next = null;
    for (const m of models) { if (m.t <= t) prev = m; else { next = m; break; } }
    return { prev, next, w: prev && next ? (t - prev.t) / (next.t - prev.t) : null };
  };
  const corrX = (x, t) => {
    if (x == null) return null;
    const { prev, next, w } = around(t), f = (m) => m.a + m.b * x;
    if (prev && next) return (1 - w) * f(prev) + w * f(next);
    return prev ? f(prev) : next ? f(next) : x;
  };
  const residAt = (t) => {
    const { prev, next, w } = around(t);
    const rp = prev && prev.resid, rn = next && next.resid;
    if (rp != null && rn != null) return (1 - w) * rp + w * rn;
    const r = rp ?? rn;
    if (r != null) return r;
    // no correction: fall back to the latest check's overall error
    const ek = src === 'wet' ? 'wet_mean_error_px' : 'mean_error_px';
    const c = S.log.checks.filter((x) => x.t_ms <= t && x[ek] != null).pop() || S.log.checks.find((x) => x[ek] != null);
    return c ? c[ek] : 0.08 * Wpx;
  };
  const halfW = (t) => clamp(residAt(t) * A.ZONE_ERR_X, A.ZONE_MIN * Wpx, A.ZONE_MAX * Wpx);
  const xs = (rows) => rows.filter((r) => gx(r) != null).map((r) => ({ t: r.t_ms, x: corrX(gx(r), r.t_ms) }));
  // Each point is smoothed with its neighbours (median of three) before the band test: WebGazer's sample-to-sample
  // noise is about as wide as the band, so single points hop in and out of it even during a steady look.
  // Returns the first row of the first look whose run starts at or after minT (ms), or null. Sets .early on the
  // detector when a run that started before minT was long enough to count: gaze passing by, not a response.
  const firstLook = (win, Tx, hw, minT = -Infinity) => {
    const g = win.filter((r) => gx(r) != null).map((r) => ({ r, x: corrX(gx(r), r.t_ms) }));
    let run = 0, start = null;
    firstLook.early = null;
    for (let i = 0; i < g.length; i++) {
      const sx = median([g[Math.max(0, i - 1)].x, g[i].x, g[Math.min(g.length - 1, i + 1)].x]);
      if (Math.abs(sx - Tx) <= hw) {
        if (!run) start = g[i].r;
        run++;
        if (run >= A.HIT_RUN) {
          if (start.t_ms >= minT) return start;
          if (firstLook.early == null) firstLook.early = start;
        }
      } else run = 0;
    }
    return null;
  };
  const preX = (pre) => { const p = xs(pre); return p.length >= 3 ? median(p.map((q) => q.x)) : null; };
  const moveFrac = (pre, win, Tx) => {
    const p0 = preX(pre), g = xs(win);
    if (p0 == null || g.length < 3) return null;
    const vx = Tx - p0;
    if (Math.abs(vx) < 0.1 * Wpx) return null; // gaze was already at that side, so there is no direction to move in
    let best = -Infinity;
    for (let i = 1; i < g.length - 1; i++) best = Math.max(best, (median([g[i - 1].x, g[i].x, g[i + 1].x]) - p0) / vx); // median of three, so one stray point can't count
    return r3(best);
  };
  return { A, Wpx, diag, gx, halfW, firstLook, moveFrac, preX, corrected: models.length > 0, models, skipped };
}

function summarizeAProbes(ss, src = 'wg') {
  const gazeRes = S.aResults.filter((r) => !SLOW_KINDS.has(r.kind)); // Run 5's slow probes have their own summary
  if (!gazeRes.length) return null;
  if (src === 'wet' && !ss.some((r) => r.wet_x != null)) return null;
  const T = aprobeTools(true, src), RAW = aprobeTools(false, src);
  const { A, Wpx, diag } = T;
  const rows = S.log.samples;
  const between = (a, b) => rows.filter((r) => r.t_ms >= a && r.t_ms < b);
  const W = A.GAZE_WINDOW_S * 1000;
  // Score one gaze probe (or one quiet window) with one set of tools.
  const scoreAt = (tools, onset, Tx) => {
    const win = between(onset, onset + W), pre = between(onset - 1000, onset);
    const gazeShare = win.length ? win.filter((r) => tools.gx(r) != null).length / win.length : 0;
    const hw = tools.halfW(onset), p0 = tools.preX(pre);
    const already = p0 != null && Math.abs(p0 - Tx) <= hw;
    const hit = tools.firstLook(win, Tx, hw, onset + (A.MIN_LOOK_MS || 0)), early = tools.firstLook.early, mf = tools.moveFrac(pre, win, Tx);
    return { gazeShare, hw, already, hit, early, mf, win };
  };
  const items = gazeRes.map((p) => {
    const answer = p.pair ? (S.pResults.find((r) => r.id === p.pair) || {}).answer || null : null;
    const base = { id: p.id, kind: p.kind, corner: p.corner, at: p.onset_video_t, pair: p.pair, answer };
    if (p.kind === 'blur') return { ...base, responded: p.key_rt_ms != null, latency_ms: p.key_rt_ms, moved: null, move_frac: null, gaze_share: null };
    if (!p.target) return { ...base, responded: null, latency_ms: null, moved: null, move_frac: null, gaze_share: null };
    const c = scoreAt(T, p.onset_ms, p.target.x), r = scoreAt(RAW, p.onset_ms, p.target.x);
    const scorable = c.gazeShare >= 0.3 && !c.already;
    return { ...base, responded: scorable ? !!c.hit : null, latency_ms: scorable && c.hit ? c.hit.t_ms - p.onset_ms : null,
      early_look_ms: c.early ? c.early.t_ms - p.onset_ms : null,
      move_frac: c.mf, moved: c.mf == null ? null : c.mf >= A.MOVE_FRAC, already_there: c.already, gaze_share: r3(c.gazeShare),
      zone_px: Math.round(c.hw), responded_raw: r.gazeShare >= 0.3 && !r.already ? !!r.hit : null,
      moved_raw: r.mf == null ? null : r.mf >= A.MOVE_FRAC, paused: c.win.some((x) => !x.playing) };
  });

  // Chance: back-to-back windows with no probe nearby, scored at both target sides.
  const quiet = (t) => S.aResults.every((p) => t < p.onset_ms - 3000 || t > p.onset_ms + aSpan(p.kind) * 1000 + 5000) && S.aPractice.every((p) => t > p.onset_ms + 8000);
  const spots = { star: 'mr', beep: 'ml' };
  const tally = { star: { n: 0, look: 0, moveN: 0, move: 0 }, beep: { n: 0, look: 0, moveN: 0, move: 0 } };
  let i = 0;
  while (i < ss.length) {
    const start = ss[i].t_ms, win = [];
    let k = i;
    while (k < ss.length && ss[k].t_ms < start + W && (k === i || ss[k].t_ms - ss[k - 1].t_ms < 500)) { win.push(ss[k]); k++; }
    if (win.length >= 0.6 * A.GAZE_WINDOW_S * CONFIG.SAMPLE_HZ && quiet(start) && quiet(start + W)) {
      for (const kind of ['star', 'beep']) {
        const tg = probeTarget(spots[kind]); if (!tg) continue;
        const c = scoreAt(T, start, tg.x);
        if (c.gazeShare < 0.3) continue;
        if (!c.already) { tally[kind].n++; if (c.hit) tally[kind].look++; }
        if (c.mf != null) { tally[kind].moveN++; if (c.mf >= A.MOVE_FRAC) tally[kind].move++; }
      }
    }
    i = Math.max(k, i + 1);
  }
  const chance = Object.fromEntries(Object.entries(tally).map(([kind, t]) => [kind, { windows: t.n, look: t.n ? r3(t.look / t.n) : null, moved: t.moveN ? r3(t.move / t.moveN) : null }]));

  const by_type = A.TYPES.filter((k) => !SLOW_KINDS.has(k)).map((kind) => {
    const its = items.filter((x) => x.kind === kind), scored = its.filter((x) => x.responded != null);
    const lat = scored.filter((x) => x.responded && x.latency_ms != null).map((x) => x.latency_ms);
    const mv = its.filter((x) => x.moved != null), raw = its.filter((x) => x.responded_raw != null);
    return { kind, shown: its.length, scored: scored.length, responded: scored.filter((x) => x.responded).length,
      rate: scored.length ? r3(scored.filter((x) => x.responded).length / scored.length) : null,
      median_latency_ms: lat.length ? Math.round(median(lat)) : null,
      moved_rate: mv.length ? r3(mv.filter((x) => x.moved).length / mv.length) : null,
      raw_rate: raw.length ? r3(raw.filter((x) => x.responded_raw).length / raw.length) : null,
      already: its.filter((x) => x.already_there).length,
      chance: chance[kind] || null };
  });
  const byAnswer = (ans) => {
    const its = items.filter((x) => x.answer === ans && x.responded != null), mv = items.filter((x) => x.answer === ans && x.moved != null);
    return { n: its.length, responded: its.filter((x) => x.responded).length, rate: its.length ? r3(its.filter((x) => x.responded).length / its.length) : null, moved_n: mv.length, moved: mv.filter((x) => x.moved).length };
  };
  const zones = items.filter((x) => x.zone_px).map((x) => x.zone_px);
  const keyFalse = S.log.events.filter((e) => e.type === 'probe_key' && e.detail.during_blur === false).filter((e) => !S.aPractice.some((p) => e.t_ms >= p.onset_ms - 500 && e.t_ms <= p.onset_ms + 6000)).length;
  const scoredAll = items.filter((x) => x.responded != null);
  return {
    planned: S.aprobes.filter((a) => !SLOW_KINDS.has(a.kind)).length, shown: items.length, scored: scoredAll.length, responded: scoredAll.filter((x) => x.responded).length,
    by_type, chance, on_lecture: byAnswer('on_lecture'), elsewhere: byAnswer('elsewhere'),
    b_false_alarms: keyFalse, screen_w: Wpx, diag_px: Math.round(diag), corrected: T.corrected, n_checks: T.models.length,
    tracker: src, skipped_checks: T.skipped.length,
    zone_reliable: !zones.some((z) => z >= Math.round(A.ZONE_MAX * Wpx) - 1), items,
  };
}

// Run 5: reaction times to the slow fades and blurs, compared with your warm-up speed and with the check-in after each.
function summarizeSlow() {
  const L = CONFIG.APROBES.SLOW;
  const isSlow = (r) => SLOW_KINDS.has(r.kind);
  if (![...S.aPractice, ...S.aResults].some(isSlow)) return null;
  const warm = S.aPractice.filter((r) => r.warmup && isSlow(r));
  const kinds = CONFIG.APROBES.TYPES.filter((k) => SLOW_KINDS.has(k));
  const base = Object.fromEntries(kinds.map((k) => {
    const rts = warm.filter((r) => r.kind === k && r.key_rt_ms != null).map((r) => r.key_rt_ms);
    const b = rts.length ? Math.round(median(rts)) : null;
    return [k, { n: rts.length, of: warm.filter((r) => r.kind === k && !r.skipped).length, median_ms: b, late_after_ms: b == null ? null : Math.round(Math.max(b * L.LATE_X, b + L.LATE_MIN_MS)) }];
  }));
  // Run 6: the session's own median for each kind, from the probes during the lecture (warm-up left out).
  const sess = Object.fromEntries(kinds.map((k) => {
    const rts = S.aResults.filter((r) => r.kind === k && !r.skipped && r.key_rt_ms != null).map((r) => r.key_rt_ms);
    const b = rts.length >= 2 ? Math.round(median(rts)) : null;
    return [k, { n: rts.length, median_ms: b, late_after_ms: b == null ? null : Math.round(Math.max(b * L.LATE_X, b + L.LATE_MIN_MS)) }];
  }));
  const cutFor = (k, which) => (which === 'session' ? sess[k] && sess[k].late_after_ms : base[k] && base[k].late_after_ms);
  const scoreBy = (r, which) => {
    if (r.skipped) return null;
    if (r.key_rt_ms == null) return 'missed';
    const cut = cutFor(r.kind, which);
    return cut == null ? 'pressed' : r.key_rt_ms > cut ? 'late' : 'on_time';
  };
  const outcome = (r) => scoreBy(r, L.BASELINE === 'session' && !r.warmup ? 'session' : 'warmup');
  const item = (r) => ({
    id: r.id, kind: r.kind, at: r.onset_video_t, warmup: !!r.warmup, outcome: outcome(r), pressed: r.skipped ? null : r.key_rt_ms != null,
    rt_ms: r.key_rt_ms, change_at_press: r.change_at_press ?? null, level_at_press: r.level_at_press ?? null,
    late_after_ms: cutFor(r.kind, L.BASELINE === 'session' && !r.warmup ? 'session' : 'warmup') ?? null, skipped: r.skipped || null, paused: !!r.paused_during,
    outcome_vs_warmup: r.warmup ? null : scoreBy(r, 'warmup'),
    pair: r.pair, answer: r.pair ? (S.pResults.find((p) => p.id === r.pair) || {}).answer || null : null,
    mw_level: r.pair ? (S.pResults.find((p) => p.id === r.pair) || {}).mw_level ?? null : null,
    // Run 6
    channel: CHANNEL[r.kind] || null, trigger: r.trigger || null, trigger_off_s: r.trigger_off_s ?? null, trigger_state: r.trigger_state ?? null,
    channel_report: r.pair ? (S.pResults.find((p) => p.id === r.pair) || {}).channel_report || null : null,
    intentional: r.pair ? (S.pResults.find((p) => p.id === r.pair) || {}).intentional ?? null : null,
    gaze_on_video: r.gaze ? r.gaze.on_video_frac : null, gaze_off_frac: r.gaze ? r.gaze.off_frac : null,
    eyes: r.gaze && r.gaze.on_video_frac != null ? (r.gaze.on_video_frac >= 0.5 ? 'on' : 'away') : null,
    state_at_onset: r.gaze ? r.gaze.state_at_onset : null, state_at_press: r.gaze ? r.gaze.state_at_press : null,
  });
  const items = S.aResults.filter(isSlow).map(item);
  const run = items.filter((x) => x.outcome != null);
  const tally = (its) => {
    const rts = its.filter((x) => x.rt_ms != null).map((x) => x.rt_ms);
    return { n: its.length, pressed: its.filter((x) => x.pressed).length, on_time: its.filter((x) => x.outcome === 'on_time').length,
      late: its.filter((x) => x.outcome === 'late').length, missed: its.filter((x) => x.outcome === 'missed').length,
      median_rt_ms: rts.length ? Math.round(median(rts)) : null };
  };
  const by_type = kinds.map((k) => ({ kind: k, ...tally(run.filter((x) => x.kind === k)), baseline: base[k], session_baseline: sess[k] }));
  const false_presses = S.log.events.filter((e) => e.type === 'probe_key' && e.label === 's' && !e.detail.during_probe).length;
  return {
    planned: S.aprobes.filter((a) => SLOW_KINDS.has(a.kind)).length, shown: items.length, run: run.length, ...tally(run),
    by_type, baseline: base, on_lecture: tally(run.filter((x) => x.answer === 'on_lecture')), elsewhere: tally(run.filter((x) => x.answer === 'elsewhere')),
    mixed: tally(run.filter((x) => x.answer === 'mixed')),
    by_level: [1, 2, 3, 4, 5].map((lv) => ({ level: lv, ...tally(run.filter((x) => x.mw_level === lv)) })),
    false_presses, skipped: items.filter((x) => x.skipped).length, warmup: warm.map(item), items,
    // Run 6: eyes vs ears. Each probe is sorted by the sense it tests and by where the tracker put your gaze while it ran
    // (on the video for at least half the time, or away). Looking away but listening shows as ears caught, eyes missed.
    by_channel_eyes: ['ears', 'eyes'].flatMap((c) => ['on', 'away'].map((e) => ({ channel: c, eyes: e, ...tally(run.filter((x) => x.channel === c && x.eyes === e)) }))),
    by_channel_report: Object.keys(CHANNEL_REPORT_NAMES).flatMap((cr) => ['ears', 'eyes'].map((c) => ({ report: cr, channel: c, ...tally(run.filter((x) => x.channel_report === cr && x.channel === c)) }))),
    by_trigger: ['schedule', 'state'].map((tg) => {
      const its = run.filter((x) => x.trigger === tg), lv = its.filter((x) => x.mw_level != null).map((x) => x.mw_level);
      return { trigger: tg, ...tally(its), mean_level: lv.length ? r3(mean(lv)) : null, elsewhere: its.filter((x) => x.mw_level >= 4).length,
        looking_away_listening: its.filter((x) => x.channel_report === 'listening' || x.channel_report === 'notes').length,
        notes: its.filter((x) => x.channel_report === 'notes').length };
    }),
    session_baseline: sess,
    rules: { ramp_s: L.RAMP_S, hold_s: L.HOLD_S, blur_max_px: L.BLUR_MAX_PX, late_x: L.LATE_X, late_min_ms: L.LATE_MIN_MS, fade_db: L.FADE_DB, baseline: L.BASELINE },
  };
}

// Each question is matched to the part of the lecture it asks about. Show how attentive the tracker thought you were in that part.
function summarizeQuestions(ss) {
  const W = CONFIG.WEIGHTS;
  const items = S.qResults.map((r) => {
    const rows = ss.filter((x) => x.video_t >= r.covers_from && x.video_t < r.covers_to);
    const attn = rows.length ? rows.reduce((a, x) => a + (W[x.state] ?? 0), 0) / rows.length : null;
    const focused = rows.length ? rows.filter((x) => x.state === 'focused').length / rows.length : null;
    return { ...r, attention: r3(attn), focused: r3(focused) };
  });
  const graded = items.filter((r) => r.kind === 'mcq');
  const rated = items.filter((r) => r.kind === 'rating');
  return {
    planned: S.qs.length, asked: items.length, graded: graded.length,
    correct: graded.filter((r) => r.correct).length, skipped: graded.filter((r) => r.skipped).length,
    mean_rating: rated.length ? r1(mean(rated.map((r) => r.rating))) : null, items,
  };
}

function computeSummary() {
  const all = S.log.samples;
  const ss = all.filter((s) => s.phase === 'watch' && s.playing && s.visible);
  const n = ss.length;
  const gaps = []; for (let i = 1; i < ss.length; i++) { const d = ss[i].t_ms - ss[i - 1].t_ms; if (d > 0 && d < 500) gaps.push(d); }
  const dt = (median(gaps) || 1000 / CONFIG.SAMPLE_HZ) / 1000;
  const counts = {}; Object.keys(STATES).forEach((k) => { counts[k] = 0; });
  ss.forEach((s) => { counts[s.state] = (counts[s.state] || 0) + 1; });

  const episodes = []; let longestFocus = 0; let run = null;
  const closeRun = () => {
    if (!run) return;
    const dur = run.n * dt;
    if (run.focused) longestFocus = Math.max(longestFocus, dur);
    else if (dur >= CONFIG.MIN_EPISODE_S) {
      const top = Object.entries(run.states).sort((a, b) => b[1] - a[1])[0][0];
      episodes.push({ start: run.start, end: run.end, duration_s: r1(dur), main_state: top, labels: [...run.labels] });
    }
    run = null;
  };
  ss.forEach((s) => {
    const f = s.state === 'focused';
    if (run && (run.focused !== f || s.t_ms - run.lastT > 1000)) closeRun();
    if (!run) run = { focused: f, start: s.video_t, n: 0, states: {}, labels: new Set(), lastT: s.t_ms };
    run.n++; run.end = s.video_t; run.lastT = s.t_ms;
    run.states[s.state] = (run.states[s.state] || 0) + 1;
    s.labels.forEach((l) => run.labels.add(l));
  });
  closeRun();

  const W = CONFIG.WEIGHTS;
  const perMin = {}, perSec = {};
  ss.forEach((s) => {
    const m = Math.floor(s.video_t / 60), sec = Math.floor(s.video_t);
    perMin[m] = perMin[m] || { f: 0, n: 0 }; perMin[m].n++; perMin[m].f += W[s.state] ?? 0;
    perSec[sec] = perSec[sec] || { st: {}, lab: {}, n: 0 };
    perSec[sec].n++; perSec[sec].st[s.state] = (perSec[sec].st[s.state] || 0) + 1;
    s.labels.forEach((l) => { perSec[sec].lab[l] = (perSec[sec].lab[l] || 0) + 1; });
  });
  const minutes = Object.keys(perMin).map(Number).sort((a, b) => a - b).map((m) => ({ minute: m, focus: r3(perMin[m].f / perMin[m].n) }));
  const seconds = Object.keys(perSec).map(Number).sort((a, b) => a - b).map((sec) => {
    const p = perSec[sec];
    const state = Object.entries(p.st).sort((a, b) => b[1] - a[1])[0][0];
    const labels = Object.entries(p.lab).filter(([, c]) => c >= p.n / 2).map(([l]) => l);
    return { s: sec, state, labels };
  });

  const byLabel = {};
  ss.forEach((s) => s.labels.forEach((l) => {
    byLabel[l] = byLabel[l] || { n: 0, off: 0, st: {} };
    byLabel[l].n++; if (s.state !== 'focused') byLabel[l].off++;
    byLabel[l].st[s.state] = (byLabel[l].st[s.state] || 0) + 1;
  }));
  const groundTruth = Object.entries(byLabel).map(([label, v]) => ({
    label, seconds: r1(v.n * dt), detected_not_focused: r3(v.off / v.n),
    most_common_state: Object.entries(v.st).sort((a, b) => b[1] - a[1])[0][0],
  }));
  const marked = ss.filter((s) => s.labels.length);
  const unmarked = ss.filter((s) => !s.labels.length);
  const markedDetected = marked.length ? r3(marked.filter((s) => s.state !== 'focused').length / marked.length) : null;
  const unmarkedFlagged = unmarked.length ? r3(unmarked.filter((s) => s.state !== 'focused').length / unmarked.length) : null;

  // Side by side: the same rows read with the fixed cutoffs and with the self-adjusting baseline.
  const altOf = (s) => S.altStates.get(s.t_ms);
  const compare = (stateOf) => {
    const ok = n > 0 && ss.every((s) => stateOf(s) != null);
    if (!ok) return null;
    return {
      score: r3(ss.reduce((a, s) => a + (W[stateOf(s)] ?? 0), 0) / n),
      looking_down: r3(ss.filter((s) => stateOf(s) === 'looking_down').length / n),
      marked_detected: marked.length ? r3(marked.filter((s) => stateOf(s) !== 'focused').length / marked.length) : null,
      unmarked_flagged: unmarked.length ? r3(unmarked.filter((s) => stateOf(s) !== 'focused').length / unmarked.length) : null,
    };
  };
  const mainStats = compare((s) => s.state), altStats = compare(altOf);
  const adaptiveCompare = {
    active: S.adaptive ? 'adaptive' : 'fixed',
    window_s: CONFIG.ADAPT_WINDOW_S, pitch_window_s: CONFIG.ADAPT_PITCH_WINDOW_S, margin: CONFIG.ADAPT_MARGIN,
    adaptive: S.adaptive ? mainStats : altStats, fixed: S.adaptive ? altStats : mainStats,
  };

  const fs = ss.filter((s) => s.face && s.blink != null);
  let blinks = 0, prev = false, eyeRun = 0, closures = 0;
  const yawnsFound = detectYawns(fs), yawns = yawnsFound.full.length, shortYawns = yawnsFound.short.length, shortYawnsEyes = yawnsFound.short.filter((y) => y.eyes).length;
  fs.forEach((s) => {
    const closed = s.blink > 0.5; if (closed && !prev) blinks++; prev = closed;
    // Eyes shut but not pointing down (looking down also lowers the eyelids).
    if (s.blink > 0.6 && (s.eye_look_down ?? 1) < 0.4) { eyeRun++; if (eyeRun === Math.round(1.5 * CONFIG.SAMPLE_HZ)) closures++; } else eyeRun = 0;
  });
  const faceMinutes = (fs.length * dt) / 60;
  const score = n ? ss.reduce((a, s) => a + (W[s.state] ?? 0), 0) / n : null;
  const share = Object.fromEntries(Object.entries(counts).map(([k, c]) => [k, n ? r3(c / n) : null]));
  const losses = Object.entries(share).filter(([k, v]) => v && (W[k] ?? 0) < 1).map(([k, v]) => ({ state: k, share: v, weight: W[k] ?? 0, points_lost: r1(v * (1 - (W[k] ?? 0)) * 100) })).sort((a, b) => b.points_lost - a.points_lost);
  const level = score == null ? null : CONFIG.LEVELS.find(([min]) => score * 100 >= min)[1];

  return {
    watched_s: r1(n * dt), attention_score: n ? r3(score) : null, level, gaze_offscreen_share: r3(ss.filter((x) => x.gaze_x != null && !gazeOnScreen(x)).length / Math.max(1, ss.filter((x) => x.gaze_x != null).length)), thresholds: thr(), screen_eld: S.baseline && S.baseline.eld != null ? r3(S.baseline.eld) : null, reference: S.ref, posture_changes: S.poseChanges,
    strict_focus: n ? r3(counts.focused / n) : null, talking_s: r1(counts.talking * dt), losses, weights: W,
    state_share: share,
    off_task_episodes: episodes.length, longest_focus_s: r1(longestFocus), episodes, minutes, seconds,
    ground_truth: groundTruth, adaptive: adaptiveCompare, marked_detected: markedDetected, unmarked_flagged: unmarkedFlagged, marked_s: r1(marked.length * dt),
    face: fs.length ? {
      minutes_with_face_data: r1(faceMinutes), blinks_per_min: r1(blinks / faceMinutes),
      avg_brow_down: r3(mean(fs.map((s) => s.brow_down))), avg_mouth_frown: r3(mean(fs.map((s) => s.mouth_frown))), yawns, short_yawns: shortYawns, short_yawns_eyes: shortYawnsEyes, eye_closures: closures,
    } : null,
    extras: { yawns, short_yawns: shortYawns, short_yawns_eyes: shortYawnsEyes, eye_closures: closures },
    checks: S.log.checks.map((c) => ({ phase: c.phase, video_t: c.video_t, n_points: (c.points || []).length, mean_error_px: c.mean_error_px, error_pct_diag: c.error_pct_diag,
      x_error_px: xyErr(c, 'wg').x, y_shift_px: xyErr(c, 'wg').y,
      wet_mean_error_px: c.wet_mean_error_px ?? null, wet_error_pct_diag: c.wet_error_pct_diag ?? null, wet_x_error_px: xyErr(c, 'wet').x, wet_y_shift_px: xyErr(c, 'wet').y })),
    drift: (() => { const v = S.log.checks.filter((c) => c.error_pct_diag != null); return v.length >= 2 ? { first: v[0].error_pct_diag, last: v[v.length - 1].error_pct_diag, change: r3(v[v.length - 1].error_pct_diag - v[0].error_pct_diag) } : null; })(),
    questions: summarizeQuestions(ss),
    probes: summarizeProbes(ss),
    self_caught: summarizeSelfCatches(ss),
    attention_probes: summarizeAProbes(ss),
    slow_probes: summarizeSlow(),
    attention_probes_wet: S.wetOn ? summarizeAProbes(ss, 'wet') : null,
    webeyetrack: S.wetOn ? {
      ready: S.wetReady, error: S.wetError, results: S.wetN, calibration_points_sent: S.wetCalibSent,
      rate_hz: S.wetFirst ? r1(S.wetN / Math.max(1, (Date.now() - S.wetFirst) / 1000)) : null,
      median_frame_ms: S.wetMs.length ? Math.round(median(S.wetMs)) : null,
      samples_with_gaze: ss.filter((r) => r.wet_x != null).length, samples_watched: ss.length,
      saved_to_database: up.enabled ? !up.noWet : null,
    } : null,
    yawn_check: summarizeYawns(yawnsFound),
    samples_total: all.length, samples_without_gaze: all.filter((s) => s.playing && s.gaze_x == null).length,
    face_analysis: S.mpReady ? 'mediapipe' : 'webgazer_landmarks',
  };
}

// Average left-right error, and average up-down shift (predicted minus true), at one accuracy check.
function xyErr(c, src) {
  const mx = src === 'wet' ? 'wet_mean_x' : 'mean_x', my = src === 'wet' ? 'wet_mean_y' : 'mean_y';
  const pts = (c.points || []).filter((p) => p[mx] != null);
  if (!pts.length) return { x: null, y: null };
  return { x: Math.round(mean(pts.map((p) => Math.abs(p[mx] - p.target_x)))), y: Math.round(mean(pts.map((p) => p[my] - p.target_y))) };
}

function ribbonSVG(sum) {
  const dur = Math.max(1, Math.ceil(M.duration || ((sum.seconds.length ? sum.seconds[sum.seconds.length - 1].s : 0) + 1)));
  const labs = [...new Set(sum.seconds.flatMap((x) => x.labels))];
  const laneH = 10, top = 14, stateH = 40;
  const H = top + stateH + 12 + labs.length * (laneH + 6) + 6;
  let out = `<svg viewBox="0 0 ${dur} ${H}" preserveAspectRatio="none" role="img" aria-label="Second-by-second attention timeline">`;
  out += `<rect x="0" y="${top}" width="${dur}" height="${stateH}" fill="#EEF2EA"/>`;
  sum.seconds.forEach((x) => { out += `<rect x="${x.s}" y="${top}" width="1.05" height="${stateH}" fill="${(STATES[x.state] || {}).color || '#EEF2EA'}"/>`; });
  labs.forEach((l, i) => {
    const y = top + stateH + 12 + i * (laneH + 6);
    sum.seconds.filter((x) => x.labels.includes(l)).forEach((x) => { out += `<rect x="${x.s}" y="${y}" width="1.05" height="${laneH}" fill="#253028"/>`; });
  });
  S.aResults.forEach((p) => { if (p.onset_video_t != null) out += `<rect x="${p.onset_video_t}" y="0" width="${Math.max(2.5, dur / 300)}" height="${top - 3}" fill="${APROBE_COLORS[p.kind]}"/>`; });
  S.log.checks.filter((c) => c.phase === 'drift' && c.video_t != null).forEach((c) => { out += `<rect x="${c.video_t}" y="0" width="${Math.max(2.5, dur / 300)}" height="${top + stateH}" fill="#000"/>`; });
  out += '</svg>';
  const step = dur > 1200 ? 300 : dur > 300 ? 60 : 30;
  let ticks = '';
  for (let t = 0; t <= dur; t += step) ticks += `<span style="position:absolute;left:${(t / dur) * 100}%;transform:translateX(${t === 0 ? '0' : '-50%'})">${fmtTime(t)}</span>`;
  const lanes = labs.length ? `<p class="small muted" style="margin-top:6px">Dark lanes, top to bottom: ${labs.map((l) => LABEL_NAMES[l]).join(', ')}.</p>` : '';
  return `<div>${out}<div style="position:relative;height:18px;font-size:12px;color:var(--muted)">${ticks}</div>${lanes}</div>`;
}

const PREVIEW_COLS = ['video_t', 'gaze_x', 'gaze_y', 'on_video', 'yaw', 'pitch', 'roll', 'eye_look_down', 'blink', 'jaw_open', 'face_dist', 'labels', 'state', 'attn'];
function previewTable() {
  const rows = S.log.samples.filter((s) => s.phase === 'watch');
  if (!rows.length) return '<p class="muted">No rows were recorded.</p>';
  const take = Math.min(24, rows.length), picked = [];
  for (let i = 0; i < take; i++) picked.push(rows[Math.floor((i * rows.length) / take)]);
  const cell = (v) => (v == null ? '<span class="muted">–</span>' : Array.isArray(v) ? esc(v.join(';') || '–') : esc(v));
  const cols = Object.keys(rows[0]).length;
  return `<p class="small muted">${rows.length.toLocaleString()} rows with ${cols} columns each. Here are ${take} of them, spread across the session.</p>
    <div class="tscroll"><table class="data mono"><tr>${PREVIEW_COLS.map((c) => `<th>${c}</th>`).join('')}</tr>
    ${picked.map((r) => `<tr>${PREVIEW_COLS.map((c) => `<td>${cell(r[c])}</td>`).join('')}</tr>`).join('')}</table></div>`;
}

function adaptiveBlock(sum) {
  const a = sum.adaptive; if (!a || !a.fixed || !a.adaptive) return '';
  const row = (name, key, isPct) => `<tr><td>${name}</td><td>${isPct ? pct(a.fixed[key]) : Math.round(a.fixed[key] * 100) + '%'}</td><td>${isPct ? pct(a.adaptive[key]) : Math.round(a.adaptive[key] * 100) + '%'}</td></tr>`;
  const better = a.adaptive.unmarked_flagged != null && a.fixed.unmarked_flagged != null && a.adaptive.unmarked_flagged < a.fixed.unmarked_flagged;
  return `<section class="block">
      <h2>Fixed cutoffs vs self-adjusting baseline</h2>
      <p class="muted">The same recorded rows, read two ways. Fixed uses one eyes-down cutoff and your calibration head pose. Self-adjusting judges eyes-down and head nod against your own level over the last ${a.window_s} s while you face the screen (eyes-down must rise ${a.margin} above it). This session used the <b>${a.active === 'adaptive' ? 'self-adjusting baseline' : 'fixed cutoffs'}</b> for the score above.</p>
      <div class="tscroll"><table class="data"><tr><th></th><th>Fixed cutoffs</th><th>Self-adjusting</th></tr>
      ${row('Attention score', 'score', false)}
      ${row('Read as looking down', 'looking_down', false)}
      ${row('Marked time the tracker flagged', 'marked_detected', true)}
      ${row('Unmarked time the tracker flagged', 'unmarked_flagged', true)}
      </table></div>
      <p class="small muted" style="margin-top:10px">${better ? 'Fewer false alarms in unmarked time is the aim. If the share of your marks that are flagged also fell, check which marks lost: eyes-only cues such as yawns and glances down are the usual ones, and a notepad beside you is still caught by the head turn.' : 'The two readings are close for this session, so your eyes-down level at the screen was already well below the cutoff.'} Judge it against what you really did. It was tuned on one session, so compare it on other people and other laptops before trusting it.</p>
    </section>`;
}

const APROBE_COLORS = { star: '#C99A1E', beep: '#0072B2', blur: '#CC79A7' };

function checkLabel(c, i) {
  if (c.phase === 'initial') return 'After calibration';
  if (c.phase === 'final') return 'When the lecture ended';
  if (c.phase === 'recal') return 'After recalibrating in your watching posture';
  return `${c.n_points === 3 ? 'Quick check' : 'Check'} ${i}`;
}

function aprobeSection(ap, apw = null) {
  const A = CONFIG.APROBES;
  const wetType = (kind) => (apw ? apw.by_type.find((t) => t.kind === kind) : null);
  const wetItem = (id) => (apw ? apw.items.find((x) => x.id === id) : null);
  const wetCell = (kind) => {
    if (kind === 'blur') return '–';
    const t = wetType(kind); if (!t) return '–';
    return t.scored ? `${t.responded} of ${t.scored} (${pct(t.rate)})<br><span class="muted small">chance ${t.chance && t.chance.look != null ? pct(t.chance.look) : '–'}</span>` : 'no gaze data';
  };
  const ms = (v) => (v == null ? '–' : `${(v / 1000).toFixed(1)} s`);
  const typeRows = ap.by_type.filter((t) => t.shown).map((t) => {
    const ch = t.kind === 'blur' ? `${ap.b_false_alarms} B press${ap.b_false_alarms === 1 ? '' : 'es'} with no blur` : t.chance && t.chance.look != null ? `${pct(t.chance.look)} look, ${pct(t.chance.moved)} move` : 'not enough quiet time';
    const rawCell = t.kind === 'blur' ? '–' : t.raw_rate == null ? '–' : pct(t.raw_rate);
    return `<tr><td>${APROBE_NAMES[t.kind]}</td><td>${t.shown}</td><td>${t.scored ? `${t.responded} of ${t.scored} (${pct(t.rate)})` : 'no gaze data'}${t.already ? `<br><span class="muted small">${t.already} not scored: gaze was already at that side</span>` : ''}</td>${apw ? `<td>${wetCell(t.kind)}</td>` : ''}<td>${rawCell}</td><td>${ms(t.median_latency_ms)}</td><td>${t.kind === 'blur' ? '–' : pct(t.moved_rate)}</td><td style="white-space:normal">${ch}</td></tr>`;
  }).join('');
  const resp = (x) => {
    if (x.kind === 'blur') return x.responded ? 'Pressed B' : 'No press';
    if (x.responded == null) return x.already_there ? '<span class="muted">gaze already at that side</span>' : '<span class="muted">too little gaze data</span>';
    if (!x.responded && x.early_look_ms != null) return `No look <span class="muted small">(gaze passed by at ${(x.early_look_ms / 1000).toFixed(1)} s, too soon to be a response)</span>`;
    return x.responded ? 'Looked' : 'No look found';
  };
  const itemRows = ap.items.map((x, i) => `<tr><td>${i + 1}</td><td>${fmtTime(x.at)}</td><td>${APROBE_NAMES[x.kind]}</td><td>${x.corner ? CORNER_NAMES[x.corner] : '–'}</td><td>${resp(x)}</td>${apw ? `<td>${x.kind === 'blur' ? '–' : wetItem(x.id) ? resp(wetItem(x.id)) : '–'}</td>` : ''}<td>${ms(x.latency_ms)}</td><td>${x.move_frac == null ? '–' : `${x.moved ? 'yes' : 'no'} (${Math.round(x.move_frac * 100)}%)`}</td><td>${answerText(x.answer, null)}</td></tr>`).join('');
  const on = ap.on_lecture, off = ap.elsewhere;
  const pairLine = on.n + off.n
    ? ` Answered when the check-in right after said <b>on the lecture</b>: ${on.n ? `${on.responded} of ${on.n}` : 'none'}. When it said <b>somewhere else</b>: ${off.n ? `${off.responded} of ${off.n}` : 'none'}.${on.moved_n + off.moved_n ? ` Gaze moved towards the star or ring: ${on.moved} of ${on.moved_n} before "on the lecture", ${off.moved} of ${off.moved_n} before "somewhere else".` : ''} That comparison is the main test: if probes catch zoning out, the second number should be lower.`
    : ' None of the probes was followed by a check-in this time, so the probes can\'t be compared with what you reported.';
  const zones = ap.items.filter((x) => x.zone_px).map((x) => x.zone_px);
  return `<section class="block">
      <h2>Attention probes</h2>
      <p class="muted">About once a minute a star appeared to the right of the video, a beep asked you to glance at the ring to its left, or the video blurred and you pressed B. You answered <b>${ap.responded} of ${ap.scored}</b> that could be scored.${pairLine}</p>
      <div class="tscroll"><table class="data"><tr><th>Probe</th><th>Shown</th><th>Answered (WebGazer)</th>${apw ? '<th>Answered (WebEyeTrack)</th>' : ''}<th>WebGazer, no correction</th><th>Typical time to answer</th><th>Gaze moved towards it</th><th>By chance, with nothing on screen</th></tr>${typeRows}</table></div>
      <p class="small muted" style="margin-top:10px">Star and beep are scored on horizontal position only, because WebGazer's up-and-down estimate drifts far more than its left-to-right one. ${ap.corrected ? `Gaze is corrected with the accuracy checks just before and after each probe (${ap.n_checks} checks this session).` : 'No accuracy checks were available, so gaze is uncorrected.'} A look counts when the corrected gaze stays within a band around the target's left-right position for ${A.HIT_RUN / CONFIG.SAMPLE_HZ * 1000} ms, starting between ${(A.MIN_LOOK_MS || 0) / 1000} and ${A.GAZE_WINDOW_S} s after the onset. Gaze that arrives sooner than ${(A.MIN_LOOK_MS || 0) / 1000} s is passing by, not a response: nobody can see a target and move their eyes that fast, especially through WebGazer's delay. The band's half-width is ${A.ZONE_ERR_X} times the horizontal error left after correction${zones.length ? ` (${Math.min(...zones)} to ${Math.max(...zones)} px here)` : ''}. "Moved towards it" means the gaze travelled at least ${Math.round(A.MOVE_FRAC * 100)}% of the way, left or right, from where it was to the target. The last column applies the same rules to stretches with no probe on screen: a look only counts as noticing if it happens clearly more often than that.</p>
      <div class="tscroll"><table class="data"><tr><th>#</th><th>At</th><th>Probe</th><th>Where</th><th>Your answer${apw ? ' (WebGazer)' : ''}</th>${apw ? '<th>WebEyeTrack</th>' : ''}<th>Time</th><th>Gaze moved towards it</th><th>Check-in right after</th></tr>${itemRows}</table></div>
      ${ap.skipped_checks ? `<p class="small muted" style="margin-top:8px">${ap.skipped_checks} accuracy check${ap.skipped_checks === 1 ? ' was' : 's were'} left out of WebGazer's correction because ${ap.skipped_checks === 1 ? 'its' : 'their'} left-right error was more than twice that of the checks around ${ap.skipped_checks === 1 ? 'it' : 'them'}.</p>` : ''}
      ${ap.zone_reliable ? '' : `<p class="verdict" style="margin:14px 0 0">The left-right error stayed large even after correction, so the band reached its widest at least once. Trust the "Gaze moved towards it" column more than "Answered" for the star and the beep. Blur doesn't depend on gaze.</p>`}
      <p class="small muted" style="margin-top:10px">One session is too few probes to decide anything. Look for two things across sessions: answers that drop before "somewhere else", and looks that clearly beat the chance column.</p>
    </section>`;
}

const SLOW_OUTCOME = { on_time: 'Noticed quickly', late: 'Noticed late', missed: 'Missed', pressed: 'Pressed' };

function slowSection(sp) {
  const L = sp.rules, sec = (v) => (v == null ? '–' : `${(v / 1000).toFixed(1)} s`);
  const how = (x) => (x.change_at_press == null ? '–' : x.kind === 'vfade' ? `volume down ${Math.round(x.change_at_press * 100)}%`
    : x.kind === 'sblur' ? `${(x.change_at_press * L.blur_max_px).toFixed(1)} px blur`
      : x.kind === 'vtext' ? `text ${Math.round(x.change_at_press * 100)}% visible` : `voice at ${Math.round(Math.max(0.08, x.change_at_press) * 100)}% volume`);
  const eyesTxt = (x) => (x.gaze_on_video == null ? '–' : `${Math.round(x.gaze_on_video * 100)}% on video`);
  const trigTxt = (x) => (x.warmup ? 'warm-up' : x.trigger === 'state' ? `tracker (${STATES[x.trigger_state] ? STATES[x.trigger_state].name.toLowerCase() : 'off'})` : 'random');
  const ans = (a, lv) => answerText(a, lv);
  const typeRows = sp.by_type.map((t) => `<tr><td>${APROBE_NAMES[t.kind]}</td><td>${t.baseline.median_ms == null ? '–' : `${sec(t.baseline.median_ms)} <span class="muted small">(${t.baseline.n} of ${t.baseline.of})</span>`}</td><td>${t.session_baseline && t.session_baseline.median_ms != null ? `${sec(t.session_baseline.median_ms)} <span class="muted small">(${t.session_baseline.n})</span>` : '–'}</td><td>${sec(L.baseline === 'session' ? t.session_baseline && t.session_baseline.late_after_ms : t.baseline.late_after_ms)}</td><td>${t.n}</td><td>${t.on_time}</td><td>${t.late}</td><td>${t.missed}</td><td>${sec(t.median_rt_ms)}</td></tr>`).join('');
  const row = (x, i) => `<tr><td>${x.warmup ? `W${i + 1}` : i + 1}</td><td>${fmtTime(x.at)}</td><td>${APROBE_NAMES[x.kind]}</td><td>${trigTxt(x)}</td><td>${x.skipped ? `<span class="muted">not run: ${x.skipped === 'no_speech' ? 'no speech voice in this browser' : 'sound was off'}</span>` : SLOW_OUTCOME[x.outcome] || '–'}</td><td>${sec(x.rt_ms)}</td><td>${how(x)}</td><td>${eyesTxt(x)}</td>${x.warmup ? '<td class="muted">warm-up</td>' : `<td>${ans(x.answer, x.mw_level)}${x.channel_report ? `<br><span class="small muted">${CHANNEL_REPORT_NAMES[x.channel_report]}</span>` : ''}</td>`}</tr>`;
  const cmp = (t) => (t.n ? `${t.on_time} quickly, ${t.late} late, ${t.missed} missed (of ${t.n}); typical time ${sec(t.median_rt_ms)}` : 'none');
  const on = sp.on_lecture, off = sp.elsewhere;
  return `<section class="block">
      <h2>Slow changes for eyes and ears</h2>
      <p class="muted">Something changed slowly (the sound faded, the picture blurred, the words "Press S" appeared, or a quiet voice said "press S") and you pressed S when you noticed (method after Kwok et al., 2024). You pressed for <b>${sp.pressed} of ${sp.run}</b>. Before check-ins that said <b>on the lecture</b>: ${cmp(on)}. Before <b>half and half</b>: ${cmp(sp.mixed)}. Before <b>somewhere else</b>: ${cmp(off)}. That comparison is the main test: if slow changes catch zoning out, "somewhere else" should come with more late presses and misses.</p>
      <div class="tscroll"><table class="data"><tr><th>Probe</th><th>Warm-up speed</th><th>Session's own speed</th><th>Counts as late after</th><th>During lecture</th><th>Quickly</th><th>Late</th><th>Missed</th><th>Typical time</th></tr>${typeRows}</table></div>
      <p class="small muted" style="margin-top:10px">The change grows for ${L.ramp_s} s (volume 100% to 0%, blur 0 to ${L.blur_max_px} px, the text from invisible to fully visible, or the voice from quiet to full volume), then holds for ${L.hold_s} s; with no press by then it counts as missed and comes back. Warm-up speed is your median time in the announced warm-up; session's own speed is your median for that kind across the lecture. A press counts as late when it is slower than ${L.late_x} times the ${L.baseline === 'session' ? "session's own speed" : 'warm-up speed'}, and at least ${L.late_min_ms / 1000} s slower. The sound fade drops ${L.fade_db || 40} dB at a steady rate, so each second sounds like the same step down. ${sp.false_presses} S press${sp.false_presses === 1 ? '' : 'es'} came with nothing changing.</p>
      <div class="tscroll"><table class="data"><tr><th>Check-in answer</th><th>Probes</th><th>Quickly</th><th>Late</th><th>Missed</th><th>Typical time</th></tr>${sp.by_level.map((b) => `<tr><td>${b.level} · ${MW_SCALE[b.level - 1]}</td><td>${b.n}</td><td>${b.on_time}</td><td>${b.late}</td><td>${b.missed}</td><td>${sec(b.median_rt_ms)}</td></tr>`).join('')}</table></div>
      ${sp.by_channel_eyes ? `<h3 style="margin-top:18px">Eyes or ears</h3>
      <p class="muted small">Each probe sorted by the sense it tests and by where the tracker put your gaze while it ran (on the video at least half the time, or away). If looking away still meant listening, ear probes should be caught about as well with the eyes away as on, while eye probes are missed more.</p>
      <div class="tscroll"><table class="data"><tr><th>Probe tests</th><th>Gaze</th><th>Probes</th><th>Quickly</th><th>Late</th><th>Missed</th><th>Typical time</th></tr>${sp.by_channel_eyes.map((b) => `<tr><td>${CHANNEL_NAMES[b.channel]}</td><td>${b.eyes === 'on' ? 'on the video' : 'away'}</td><td>${b.n}</td><td>${b.on_time}</td><td>${b.late}</td><td>${b.missed}</td><td>${sec(b.median_rt_ms)}</td></tr>`).join('')}</table></div>
      <p class="muted small" style="margin-top:10px">The same probes sorted by what you said in the check-in about your eyes and ears at that moment:</p>
      <div class="tscroll"><table class="data"><tr><th>You said</th><th>Probe tests</th><th>Probes</th><th>Quickly</th><th>Late</th><th>Missed</th></tr>${sp.by_channel_report.filter((b) => b.n).map((b) => `<tr><td>${CHANNEL_REPORT_NAMES[b.report]}</td><td>${CHANNEL_NAMES[b.channel]}</td><td>${b.n}</td><td>${b.on_time}</td><td>${b.late}</td><td>${b.missed}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">no check-ins yet</td></tr>'}</table></div>` : ''}
      ${sp.by_trigger ? `<h3 style="margin-top:18px">Random or started by the tracker</h3>
      <p class="muted small">Tracker-started probes began after the tracker read you as off the video for ${CONFIG.APROBES.TRIGGER.HOLD_S} s. If its "off" moments are real zone-outs, their check-ins should say "elsewhere" (4-5) more often and the probes should be missed more. If they are mostly looking away while listening, the eyes-and-ears answer will say so.</p>
      <div class="tscroll"><table class="data"><tr><th>Started</th><th>Probes</th><th>Quickly</th><th>Late</th><th>Missed</th><th>Average check-in (1-5)</th><th>Said 4-5</th><th>Said listening, eyes away</th><th>of which taking notes</th></tr>${sp.by_trigger.map((b) => `<tr><td>${b.trigger === 'state' ? 'By the tracker' : 'At random'}</td><td>${b.n}</td><td>${b.on_time}</td><td>${b.late}</td><td>${b.missed}</td><td>${b.mean_level ?? '–'}</td><td>${b.elsewhere}</td><td>${b.looking_away_listening}</td><td>${b.notes}</td></tr>`).join('')}</table></div>` : ''}
      <div class="tscroll"><table class="data"><tr><th>#</th><th>At</th><th>Probe</th><th>Started</th><th>Result</th><th>Time</th><th>Change when you pressed</th><th>Gaze while it ran</th><th>Check-in right after</th></tr>${sp.warmup.map(row).join('')}${sp.items.map(row).join('')}</table></div>
      <p class="small muted" style="margin-top:10px">One session is too few probes to decide anything. Look across sessions for late presses and misses that pile up before "somewhere else".</p>
    </section>`;
}

function renderReport() {
  const sum = S.log.summary; if (!sum) return;
  const initial = S.log.checks.find((c) => c.phase === 'initial');
  const drifts = S.log.checks.filter((c) => c.phase === 'drift');

  const saved = up.enabled ? TABLES.map((t) => `<tr><td>${t}</td><td>${up.sent[t].toLocaleString()}</td><td>${up.queued[t].toLocaleString()}</td></tr>`).join('') : '';
  const allSaved = up.enabled && up.pending() === 0 && !up.lastError;
  const saveStatus = !up.enabled
    ? '<div class="status"><span class="dot"></span><span>This session lives only on this device. Download it below before you close the tab.</span></div>'
    : allSaved
      ? `<div class="status ok"><span class="dot"></span><span>Every row reached the database. Session id <code>${S.sessionId}</code>.</span></div>`
      : `<div class="status bad"><span class="dot"></span><span>${up.pending().toLocaleString()} rows haven't reached the database yet${up.lastError ? ` (${esc(up.lastError)})` : ''}. Keep this tab open, try again, and download a copy.</span></div>`;

  const gt = sum.ground_truth.length
    ? `<div class="tscroll"><table class="data"><tr><th>What you marked</th><th>Time</th><th>Tracker also said not focused</th><th>Most common reading</th></tr>
       ${sum.ground_truth.map((g) => `<tr><td>${LABEL_NAMES[g.label]}</td><td>${fmtTime(g.seconds)}</td><td>${pct(g.detected_not_focused)}</td><td>${(STATES[g.most_common_state] || {}).name || g.most_common_state}</td></tr>`).join('')}
       <tr><td>Time you didn't mark</td><td></td><td>${pct(sum.unmarked_flagged)}</td><td>Ideally low: you were watching</td></tr></table></div>`
    : '<p class="muted">You didn’t mark any behaviours with the keys, so there’s nothing to check the tracker against. Next time press N when you write notes, and L or R when you look away.</p>';

  const eps = sum.episodes.slice(0, 30);
  const moments = eps.length
    ? `<div class="tscroll"><table class="data"><tr><th>Video time</th><th>Lasted</th><th>Tracker read</th><th>You marked</th></tr>
       ${eps.map((e) => `<tr><td>${fmtTime(e.start)}–${fmtTime(e.end)}</td><td>${e.duration_s}s</td><td>${(STATES[e.main_state] || {}).name || e.main_state}</td><td>${e.labels.length ? e.labels.map((l) => LABEL_NAMES[l]).join(', ') : '<span class="muted">nothing</span>'}</td></tr>`).join('')}</table></div>
       ${sum.episodes.length > 30 ? `<p class="small muted" style="margin-top:8px">Showing 30 of ${sum.episodes.length}. The full list is in the download.</p>` : ''}`
    : '<p class="muted">Attention never left the video for more than a couple of seconds.</p>';

  const bars = sum.minutes.map((m) => `<div style="height:${Math.max(2, m.focus * 100)}%" title="Minute ${m.minute + 1}: ${pct(m.focus)} focused"></div>`).join('');
  const face = sum.face;
  const q = sum.questions;
  const pr = sum.probes;
  const zc = sum.self_caught;
  const zSection = zc && zc.count ? `
    <section class="block">
      <h2>Times you caught yourself zoning out</h2>
      <p class="muted">You pressed Z ${zc.count} time${zc.count > 1 ? 's' : ''}. For each press, the report looks at the stretch you said you were away: a few seconds counts as 5, half a minute as 30, a minute or more as 60, and 10 seconds if you didn't answer. Average attention in those stretches: <b>${pct(zc.attention_during)}</b>. The rest of the lecture: <b>${pct(zc.attention_rest)}</b>. This covers the zoning out you noticed yourself. The check-ins below cover the kind you didn't.</p>
      <div class="tscroll"><table class="data"><tr><th>#</th><th>Pressed at</th><th>You were away for</th><th>Stretch compared</th><th>App's attention in that stretch</th><th>Gaze beyond the screen</th><th>Most common reading</th></tr>
      ${zc.items.map((z, i) => `<tr><td>${i + 1}</td><td>${fmtTime(z.pressed_at)}</td><td>${z.away ? AWAY_LABELS[z.away] : '<span class="muted">not answered</span>'}</td><td>${fmtTime(z.window_from)}–${fmtTime(z.window_to)}</td><td>${pct(z.attention)}</td><td>${pct(z.offscreen)}</td><td>${z.top_state ? ((STATES[z.top_state] || {}).name || z.top_state) : '–'}</td></tr>`).join('')}
      </table></div>
    </section>` : '';
  const pSection = pr && pr.asked ? `
    <section class="block">
      <h2>Zone-out check-ins</h2>
      <p class="muted">You said your mind was somewhere else ${pr.elsewhere} of ${pr.asked} times${pr.mixed ? ` and half and half ${pr.mixed} times` : ''}${pr.elsewhere ? ` (${pr.aware} already noticed, ${pr.unaware} only noticed when asked)` : ''}. Next to each answer is what the app read in the ${CONFIG.PROBES.WINDOW_S} seconds before it.${pr.attention_on_lecture != null && pr.attention_elsewhere != null ? ` Average attention before "on the lecture": <b>${pct(pr.attention_on_lecture)}</b>; before "somewhere else": <b>${pct(pr.attention_elsewhere)}</b>.` : ''} With this few check-ins it is only a hint. Across many people it becomes the main test of whether the app can spot zoning out.</p>
      <div class="tscroll"><table class="data"><tr><th>#</th><th>Asked at</th><th>Your answer</th><th>Noticed before?</th><th>App's attention, previous ${CONFIG.PROBES.WINDOW_S} s</th><th>Previous 10 s</th><th>Gaze beyond the screen</th><th>Most common reading</th></tr>
      ${pr.items.map((r, i) => `<tr><td>${i + 1}</td><td>${fmtTime(r.asked_at)}</td><td>${answerText(r.answer, r.mw_level)}</td><td>${r.aware == null ? '–' : r.aware ? 'Yes' : 'No, only when asked'}</td><td>${pct(r.attention)}</td><td>${pct(r.attention_10)}</td><td>${pct(r.offscreen)}</td><td>${r.top_state ? ((STATES[r.top_state] || {}).name || r.top_state) : '–'}</td></tr>`).join('')}
      </table></div>
    </section>` : '';
  const ap = sum.attention_probes;
  const aSection = (ap && ap.shown ? aprobeSection(ap, sum.attention_probes_wet) : '') + (sum.slow_probes && (sum.slow_probes.shown || sum.slow_probes.warmup.length) ? slowSection(sum.slow_probes) : '');
  const yc = sum.yawn_check;
  const qSection = q && q.asked ? `
    <section class="block">
      <h2>Quick questions</h2>
      <p class="muted">${q.graded ? 'Graded automatically.' : 'Self-ratings, so not graded.'} Each question is matched to the part of the lecture it asks about. With only a few questions this is rough, and says more across a group of students than for one person.</p>
      <div class="tscroll"><table class="data"><tr><th>#</th><th>Asked at</th>${q.graded ? '<th>Your answer</th><th>Result</th>' : '<th>Rating (1–5)</th>'}<th>Time to answer</th><th>Attention in this part</th></tr>
      ${q.items.map((r, i) => `<tr><td>${i + 1}</td><td>${fmtTime(r.asked_at)}</td>${r.kind === 'mcq'
        ? `<td style="white-space:normal;min-width:200px">${r.skipped ? '<span class="muted">didn’t catch it</span>' : esc(r.answer_text)}</td><td style="white-space:normal;min-width:200px">${r.correct ? 'Correct' : r.skipped ? 'Skipped' : `Wrong. Right answer: ${esc(r.correct_text)}`}</td>`
        : `<td>${r.rating}</td>`}<td>${(r.rt_ms / 1000).toFixed(1)} s</td><td>${pct(r.attention)}</td></tr>`).join('')}
      </table></div>
    </section>` : '';

  const talkNote = sum.talking_s >= 3 && !S.log.samples.some((r) => r.labels.includes('talking'))
    ? ` The tracker also heard you talking for about ${Math.round(sum.talking_s)} seconds that you didn't mark. Press T when you talk next time so it can be checked.` : '';
  let verdict;
  if (sum.marked_detected == null) verdict = 'You didn’t mark any behaviours, so this report can show where the tracker lost your attention but can’t say whether it was right.';
  else verdict = `When you marked a behaviour, the tracker agreed you weren't focused <b>${pct(sum.marked_detected)}</b> of the time. When you didn't mark anything, it wrongly flagged you <b>${pct(sum.unmarked_flagged)}</b> of the time. ${sum.marked_detected >= 0.7 && (sum.unmarked_flagged ?? 0) <= 0.25 ? 'That is a usable signal.' : 'Look at the table below to see which behaviours it misses, and at the timeline to see where it raised false alarms.'}${talkNote}`;

  $('report').innerHTML = `
    <header>
      <h1>${esc(S.participant)}'s session</h1>
      <p class="muted">${esc(S.device)} · ${esc(M.title || M.videoId)} · watched ${fmtTime(sum.watched_s)}</p>
    </header>

    <div class="metrics">
      <div class="metric lead"><b>${pct(sum.attention_score)}</b><span>attention score · ${sum.level || 'n/a'}</span></div>
      <div class="metric"><b>${pct(sum.strict_focus)}</b><span>of the time fully focused on the lecture</span></div>
      <div class="metric"><b>${pct(sum.marked_detected)}</b><span>of your marked distractions it caught</span></div>
      <div class="metric"><b>${pct(sum.unmarked_flagged)}</b><span>of unmarked time it flagged (includes talking)</span></div>
      <div class="metric"><b>${sum.off_task_episodes}</b><span>times attention left for ${CONFIG.MIN_EPISODE_S}s or more</span></div>
      <div class="metric"><b>${initial && initial.mean_error_px != null ? `${Math.round(initial.mean_error_px)} px` : 'n/a'}</b><span>gaze error after calibration</span></div>
      ${q && q.graded ? `<div class="metric"><b>${q.correct} of ${q.graded}</b><span>quick questions answered correctly</span></div>` : ''}
      ${pr && pr.asked ? `<div class="metric"><b>${pr.elsewhere} of ${pr.asked}</b><span>check-ins where your mind was somewhere else</span></div>` : ''}
      ${zc && zc.count ? `<div class="metric"><b>${zc.count}</b><span>times you caught yourself zoning out</span></div>` : ''}
      ${ap && ap.scored ? `<div class="metric"><b>${ap.responded} of ${ap.scored}</b><span>attention probes you answered</span></div>` : ''}
    </div>
    <p class="verdict">${verdict}</p>

    <section class="block">
      <h2>How the score adds up</h2>
      <p class="muted">Each moment counts fully, partly or not at all, depending on what the tracker saw. The score is the average. Here is where the missing points went.</p>
      <div class="tscroll"><table class="data"><tr><th>What the tracker saw</th><th>Share of time</th><th>Counts as</th><th>Points lost</th></tr>
      <tr><td>${STATES.focused.name}</td><td>${pct(sum.state_share.focused)}</td><td>100%</td><td>0</td></tr>
      ${sum.losses.map((l) => `<tr><td>${(STATES[l.state] || {}).name || l.state}</td><td>${pct(l.share)}</td><td>${Math.round(l.weight * 100)}%</td><td>${l.points_lost}</td></tr>`).join('')}
      </table></div>
      <p class="small muted" style="margin-top:10px">Looking down and talking count half because the webcam can't tell note-taking from a phone, or talking about the lecture from talking about something else. These weights are judgement calls. Change <code>WEIGHTS</code> at the top of <code>app.js</code> to see how the score moves. Levels: 80% and above is High, 60% to 80% is Moderate, below that is Low.</p>
    </section>

    ${adaptiveBlock(sum)}

    <section class="block">
      <h2>Second by second</h2>
      <p class="muted">Each thin slice is one second of the lecture, coloured by what the tracker read. The dark lanes below are the moments you marked. Black lines are accuracy checks${S.aResults.length ? ', and the short marks above the strip are attention probes' : ''}.</p>
      <div class="ribbon-wrap">${ribbonSVG(sum)}</div>
      <div class="legend">${Object.entries(STATES).map(([k, v]) => `<span><i style="background:${v.color}"></i>${v.name} ${pct(sum.state_share[k])}</span>`).join('')}<span><i style="background:#000"></i>Accuracy check</span>${S.aResults.length ? Object.entries(APROBE_COLORS).map(([k, c]) => `<span><i style="background:${c}"></i>${APROBE_NAMES[k]} probe</span>`).join('') : ''}</div>
    </section>

    <section class="block">
      <h2>Did it notice what you did?</h2>
      <p class="muted">This is the real test. For each behaviour you marked, how often the tracker also said you weren't focused. You want high numbers for your marks and a low number for unmarked time.</p>
      ${gt}
    </section>

    <section class="block">
      <h2>When attention left the video</h2>
      <p class="muted">Every stretch of ${CONFIG.MIN_EPISODE_S} seconds or more where the tracker said you weren't focused, next to what you marked at the time.</p>
      ${moments}
    </section>

    ${zSection}

    ${pSection}

    ${aSection}

    ${qSection}

    <section class="block">
      <h2>Focus per minute</h2>
      <div class="bars">${bars}</div>
      <div class="bar-axis"><span>minute 1</span><span>minute ${sum.minutes.length}</span></div>
    </section>

    <section class="block">
      <h2>Did calibration hold?</h2>
      <p class="muted">Error is the average distance between where you looked and where the tracker placed your gaze, as a share of the screen diagonal. "Up-down shift" is how far the tracker placed your gaze below (+) or above (−) the dots on average: Runs 1 and 2 showed WebGazer's gaze sinking several hundred pixels once the head tilted down to watch.${sum.webeyetrack ? ' WebEyeTrack ran alongside, learning from the same calibration clicks.' : ''}</p>
      <div class="tscroll"><table class="data"><tr><th>Check</th><th>Video time</th><th>WebGazer error</th><th>WebGazer up-down shift</th>${sum.webeyetrack ? '<th>WebEyeTrack error</th><th>WebEyeTrack up-down shift</th>' : ''}</tr>
      ${sum.checks.map((c, i) => `<tr><td>${checkLabel(c, i)}</td><td>${c.video_t == null ? 'before the video' : fmtTime(c.video_t)}</td><td>${c.mean_error_px == null ? 'no data' : `${pct(c.error_pct_diag)} (${Math.round(c.mean_error_px)} px)`}</td><td>${c.y_shift_px == null ? '–' : `${c.y_shift_px > 0 ? '+' : ''}${c.y_shift_px} px`}</td>${sum.webeyetrack ? `<td>${c.wet_mean_error_px == null ? 'no data' : `${pct(c.wet_error_pct_diag)} (${Math.round(c.wet_mean_error_px)} px)`}</td><td>${c.wet_y_shift_px == null ? '–' : `${c.wet_y_shift_px > 0 ? '+' : ''}${c.wet_y_shift_px} px`}</td>` : ''}</tr>`).join('')}
      </table></div>
      ${sum.webeyetrack ? `<p class="small muted" style="margin-top:8px">${sum.webeyetrack.ready ? `WebEyeTrack gave gaze in ${sum.webeyetrack.samples_watched ? pct(sum.webeyetrack.samples_with_gaze / sum.webeyetrack.samples_watched) : '–'} of the recorded rows, at about ${sum.webeyetrack.rate_hz ?? '–'} estimates per second (${sum.webeyetrack.median_frame_ms ?? '–'} ms per frame). It received ${sum.webeyetrack.calibration_points_sent} calibration points.${sum.webeyetrack.saved_to_database === false ? ' Its gaze was not saved to the database (the columns are missing), only to the download.' : ''}` : `WebEyeTrack didn't run: ${esc(sum.webeyetrack.error || 'no reason given')}.`}</p>` : ''}
      ${!drifts.length ? '<p class="muted small" style="margin-top:8px">No accuracy checks ran during the lecture. Choose an interval on the first screen to measure drift.</p>' : ''}
    </section>

    ${face ? `<section class="block">
      <h2>Face signals</h2>
      <p class="muted">Raw expression scores from 0 to 1. Treat them as exploratory: lowered brows can mean confusion, concentration, or just the lighting.</p>
      <div class="tscroll"><table class="data">
        <tr><td>Average brow lowering (frown)</td><td>${face.avg_brow_down}</td></tr>
        <tr><td>Average mouth frown</td><td>${face.avg_mouth_frown}</td></tr>
        <tr><td>Blinks per minute</td><td>${face.blinks_per_min}</td></tr>
        <tr><td>Full yawns</td><td>${face.yawns}</td></tr>
        <tr><td>Possible short or covered yawns</td><td>${face.short_yawns ?? 0} (${face.short_yawns_eyes ?? 0} with the eyes also closing or squeezing)</td></tr>
        <tr><td>Long eye closures (exploratory)</td><td>${face.eye_closures}</td></tr>
        <tr><td>Talking</td><td>${fmtTime(sum.talking_s)}</td></tr>
        <tr><td>Minutes with face data</td><td>${face.minutes_with_face_data}</td></tr>
      </table></div>
    </section>` : `<section class="block"><h2>Face signals</h2><p class="muted">Expression analysis was off or didn't load${S.mpError ? ` (${esc(S.mpError)})` : ''}, so head pose came from WebGazer's landmarks.</p></section>`}

    ${yc && yc.marked ? `<section class="block">
      <h2>Yawn check</h2>
      <p class="muted">You marked ${yc.marked} yawn${yc.marked > 1 ? 's' : ''}. The app found ${yc.detected} as full yawns (jaw wide open for ${CONFIG.YAWN_FULL_S} s or more) and ${yc.detected_short} more as possible short or covered yawns (open for ${CONFIG.YAWN_SHORT_S} s or more), ${yc.detected_short_eyes} of those with the eyes also closing or squeezing. Outside your marks it found ${yc.unmarked_detections} full and ${yc.unmarked_short} possible short yawns (${yc.unmarked_short_eyes} with the eye check). A hand over your mouth can leave only a brief opening, and the last columns show what the camera saw.</p>
      <div class="tscroll"><table class="data"><tr><th>#</th><th>At</th><th>Length</th><th>Found</th><th>Highest jaw-open</th><th>Face lost</th><th>Highest eye-closing</th><th>Highest eye-squeeze</th></tr>
      ${yc.items.map((y, i) => `<tr><td>${i + 1}</td><td>${fmtTime(y.at)}</td><td>${y.length_s} s</td><td>${y.detected ? 'Yes, full' : y.short_eyes ? 'Yes, short, eyes agree' : y.short_found ? 'Yes, short, jaw only' : 'No'}</td><td>${y.max_jaw_open == null ? 'no reading' : y.max_jaw_open}</td><td>${pct(y.face_lost)}</td><td>${y.max_blink == null ? 'no reading' : y.max_blink}</td><td>${y.max_eye_squint == null ? 'no reading' : y.max_eye_squint}</td></tr>`).join('')}
      </table></div>
    </section>` : ''}

    <section class="block">
      <h2>The raw data</h2>
      <p class="muted">This is what was actually recorded: one row every 100 milliseconds. All 52 expression scores are in the download as well.</p>
      ${previewTable()}
    </section>

    <section class="block">
      <h2>The rules behind the readings</h2>
      <p class="muted">The first rule that applies wins. Head angles are measured against how you sat during calibration.</p>
      <div class="tscroll"><table class="data"><tr><th>Reading</th><th>When it applies</th></tr>
        <tr><td>No face in camera</td><td>The camera can't see a face</td></tr>
        <tr><td>Head turned sideways</td><td>Head turned more than ${CONFIG.YAW_DEG}° from your calibration pose</td></tr>
        <tr><td>Head tipped up or down</td><td>Head tipped more than ${CONFIG.PITCH_DEG}° either way</td></tr>
        <tr><td>Looking down</td><td>${S.adaptive ? adaptiveRuleText() : S.natural && !CONFIG.NATURAL_EYES_DOWN ? `Head nodded down more than ${CONFIG.DOWN_PITCH_DEG}° from your calibration pose. Eyes pointing down on their own is not counted in natural watching, because it is usually reading captions, heavy eyelids, or a glance at the keys.` : `Eyes pointing down (score above ${thr().eyes_down} over 1 s${S.ref && S.ref.thresholds.personal.eyes_down ? ', set from your notepad clip' : ''}${screenRaised() ? `, raised because your eyes-down level while looking at the screen was ${r3(S.baseline.eld)}` : ''}) or head nodded down more than ${CONFIG.DOWN_PITCH_DEG}°`}</td></tr>
        <tr><td>Talking</td><td>Jaw moving in short bursts over 2 s (signal above ${thr().talk_std}${S.ref && S.ref.thresholds.personal.talking ? ', set from your speaking clip' : ''}) and open ${CONFIG.TALK_MEAN} or more on average, but not within ${CONFIG.YAWN_QUIET_S} s after the jaw opened wide, which is a yawn</td></tr>
        <tr><td>Eyes off the video</td><td>Gaze on the screen but outside the video for most of ${CONFIG.GAZE_OFF_S} s. Gaze that lands beyond the edge of the screen is not counted${sum.gaze_offscreen_share ? ` (${pct(sum.gaze_offscreen_share)} of your watching time in this session)` : ''}, because that can't be a look at the video and usually means WebGazer is overshooting.</td></tr>
        <tr><td>Focused</td><td>None of the above</td></tr>
      </table></div>
      <p class="small muted" style="margin-top:10px">Eyes pointing down with the head turned less than ${CONFIG.NOTEPAD_YAW_MAX}° counts as looking down, so a notepad on either side isn't treated as turning away. If you hold a new head posture for ${CONFIG.POSE_SETTLE_S} seconds, it becomes your new reference. ${sum.posture_changes && sum.posture_changes.length ? `That happened ${sum.posture_changes.length} time${sum.posture_changes.length > 1 ? 's' : ''} in this session, at ${sum.posture_changes.map((c) => fmtTime(c.video_t)).join(', ')}.` : 'It did not need to happen in this session.'}</p>
    </section>

    <section class="block">
      <h2>Save your data</h2>
      ${saveStatus}
      ${up.enabled ? `<div class="tscroll"><table class="data"><tr><th>Table</th><th>Saved</th><th>Recorded</th></tr>${saved}</table></div>` : ''}
      <div class="actions">
        ${up.enabled && !allSaved ? '<button id="retry" type="button">Try saving again</button>' : ''}
        <button id="dl-json" type="button">Download everything (JSON)</button>
        <button class="ghost" id="dl-csv" type="button">Download rows (CSV)</button>
        ${REC.chunks.length ? '<button class="ghost" id="dl-rec" type="button">Download webcam video</button>' : ''}
      </div>
      ${REC.chunks.length ? '<p class="hint">The webcam video exists only on this device. Download it now, because it is lost when you close the tab.</p>' : ''}
    </section>`;

  $('dl-json').onclick = () => { S.dl = true; download(`gaze-${slug()}.json`, JSON.stringify({ ...S.log, blendshape_names: S.bsNames, baseline: S.baseline }), 'application/json'); };
  $('dl-csv').onclick = () => { S.dl = true; download(`gaze-${slug()}-rows.csv`, toCSV(S.log.samples), 'text/csv'); };
  if ($('dl-rec')) $('dl-rec').onclick = () => { REC.downloaded = true; download(`gaze-${slug()}-webcam.${REC.mime.includes('mp4') ? 'mp4' : 'webm'}`, new Blob(REC.chunks, { type: REC.mime }), REC.mime); };
  if ($('retry')) $('retry').onclick = async () => { await up.flush(); renderReport(); };
}

function slug() { return `${S.participant}-${S.log.session.started_at.slice(0, 16)}`.replace(/[^a-z0-9-]+/gi, '-').toLowerCase(); }

function toCSV(rows) {
  if (!rows.length) return '';
  const cols = Object.keys(rows[0]);
  const cell = (v) => {
    if (v == null) return '';
    if (Array.isArray(v)) v = v.join(';');
    v = String(v);
    return /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : v;
  };
  return [cols.join(','), ...rows.map((r) => cols.map((c) => cell(r[c])).join(','))].join('\n');
}

function download(name, content, type) {
  const blob = content instanceof Blob ? content : new Blob([content], { type });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

window.addEventListener('beforeunload', (e) => {
  const unsavedRec = REC.chunks.length && !REC.downloaded;
  if (S.started && (up.pending() > 0 || !S.finished || unsavedRec || (S.finished && !up.enabled && !S.dl))) { e.preventDefault(); e.returnValue = ''; }
});

// ---------------- wire up ----------------
initSetup();
initMarks();
setPhase('setup');
$('to-calibrate').onclick = beginCalibration;
$('recalibrate').onclick = async () => { webgazer.showPredictionPoints(false); await webgazer.clearData(); logEvent('recalibrate'); S.adaptRows = []; await enterFullscreen(); startCalibration(); };
$('start-video').onclick = startWatching;
$('pp').onclick = togglePlay;
$('vshield').onclick = togglePlay;
$('btn-end').onclick = endSession;
$('btn-zone').onclick = catchZone;
document.querySelectorAll('#zbar button').forEach((b) => { b.onmousedown = (e) => e.preventDefault(); b.onclick = () => answerZ(Number(b.dataset.z)); });
$('btn-keys').onclick = () => $('keys').classList.toggle('show');