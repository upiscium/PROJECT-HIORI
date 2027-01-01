import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Voice } from "@/lib/api";

/** Reads a reply aloud with a Japanese voice of the device itself, or with a voice of TSUMGI on the owner's network when one
 *  was chosen.  A voice that the browser says works over the network (localService is false) is never used. */
export function japaneseVoice(voices: SpeechSynthesisVoice[]): SpeechSynthesisVoice | null {
  const own = voices.filter((voice) => voice.localService === true && /^ja(?:[-_]|$)/i.test(voice.lang));
  return own.find((voice) => voice.default) ?? own[0] ?? null;
}

// Android refuses more than about 4,000 characters at once and Chrome may fall silent in a long one: short pieces in a row.
export const PIECE = 160;

/** The reply cut at the ends of lines and sentences; a longer sentence is cut at a comma, else by length. */
export function pieces(text: string): string[] {
  const out: string[] = [];
  for (const sentence of text.match(/[^\n。！？!?]+[。！？!?]*[」』）)]*|[。！？!?]+/g) ?? []) {
    let rest = [...sentence.trim()];
    while (rest.length > PIECE) {
      const comma = Math.max(rest.lastIndexOf("、", PIECE - 1), rest.lastIndexOf(" ", PIECE - 1));
      const end = comma > 0 ? comma + 1 : PIECE;
      out.push(rest.slice(0, end).join("").trim());
      rest = rest.slice(end);
    }
    out.push(rest.join("").trim());
  }
  return out.filter((piece) => /[\p{L}\p{N}]/u.test(piece));
}

const TOGETHER = 80;

/** For TSUMGI: the first sentence alone, so that it starts soon, and after it short ones together, because each request takes its time. */
export function requests(text: string): string[] {
  const [first, ...rest] = pieces(text);
  if (first === undefined) return [];
  const out = [first];
  for (const piece of rest) {
    const last = out[out.length - 1];
    if (out.length > 1 && [...last, ...piece].length < TOGETHER) out[out.length - 1] = `${last}\n${piece}`;
    else out.push(piece);
  }
  return out;
}

const engine = () => (typeof window !== "undefined" && typeof SpeechSynthesisUtterance !== "undefined" ? window.speechSynthesis : undefined);

/** One empty moment of sound: played at the press, so that the phone lets the same player play what comes later. */
const SILENCE = "data:audio/wav;base64,UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==";

type Reading = {
  turn: number;
  held: SpeechSynthesisUtterance[]; // Safari drops one that nobody holds, and its end is then never told
  asked: AbortController; // stops what is still being made
  player: HTMLAudioElement | null;
};

export type ReadAloud = {
  device: boolean; // the device has a Japanese voice
  ready: boolean;
  reading: number | null; // the turn being read
  waiting: boolean; // for the sound of TSUMGI
  failed: number | null; // the turn that could not be read
  changed: number | null; // the turn that the device's voice read, because TSUMGI did not
  start: (turn: number, text: string) => void;
  stop: (turn?: number) => void;
};

/** ``voice``: the chosen voice of TSUMGI; null: the voice of the device. */
export function useReadAloud(voice: Voice | null): ReadAloud {
  const [device, setDevice] = useState(false);
  const [reading, setReading] = useState<number | null>(null);
  const [waiting, setWaiting] = useState(false);
  const [failed, setFailed] = useState<number | null>(null);
  const [changed, setChanged] = useState<number | null>(null);
  const now = useRef<Reading | null>(null);
  const player = useRef<HTMLAudioElement | null>(null);

  const stop = useCallback((turn?: number) => {
    const old = now.current;
    if (!old || (turn !== undefined && old.turn !== turn)) return;
    now.current = null;
    setReading(null);
    setWaiting(false);
    old.asked.abort();
    old.player?.pause();
    engine()?.cancel();
  }, []);

  useEffect(() => {
    const synth = engine();
    // Some browsers fill the list a moment later, and then say so.
    const look = () => setDevice(!!synth && japaneseVoice(synth.getVoices()) !== null);
    const leave = () => stop(); // the browser would go on reading after a reload
    look();
    synth?.addEventListener?.("voiceschanged", look);
    window.addEventListener("pagehide", leave);
    return () => {
      synth?.removeEventListener?.("voiceschanged", look);
      window.removeEventListener("pagehide", leave);
      stop();
    };
  }, [stop]);

  const start = useCallback((turn: number, text: string) => {
    stop();
    setFailed(null);
    setChanged(null);
    const mine: Reading = { turn, held: [], asked: new AbortController(), player: null };
    const over = (bad: boolean) => {
      if (now.current !== mine) return; // stopped, or another reply is being read
      stop();
      if (bad) setFailed(turn);
    };

    /** False: the device has no voice. */
    const withDevice = (parts: string[]): boolean => {
      const synth = engine();
      // Chosen at the press, never left to the browser: its own choice could be a voice over the network.
      const own = synth ? japaneseVoice(synth.getVoices()) : null;
      if (!synth || !own) {
        setDevice(false);
        return false;
      }
      mine.held = parts.map((part, index) => {
        const piece = new SpeechSynthesisUtterance(part);
        piece.voice = own;
        piece.lang = own.lang;
        piece.onerror = () => over(true);
        if (index === parts.length - 1) piece.onend = () => over(false);
        return piece;
      });
      for (const piece of mine.held) synth.speak(piece);
      return true;
    };

    const withTsumgi = async (parts: string[], chosen: Voice) => {
      const audio = (mine.player = player.current ??= new Audio());
      audio.src = SILENCE;
      void audio.play()?.catch(() => undefined); // at the press itself
      const ask = (index: number) => {
        const made = parts[index] === undefined ? null : api.speech({ model: chosen.model, voice: chosen.name, text: parts[index] }, mine.asked.signal);
        made?.catch(() => undefined); // told where it is awaited
        return made;
      };
      let at = 0;
      try {
        let next = ask(0);
        for (; next; at += 1) {
          setWaiting(true);
          const sound = await next;
          if (now.current !== mine) return;
          setWaiting(false);
          next = ask(at + 1); // made while this one is heard
          await play(audio, sound, mine.asked.signal);
          if (now.current !== mine) return;
        }
        over(false);
      } catch {
        if (now.current !== mine) return;
        mine.asked.abort(); // the one after it, too
        setWaiting(false);
        if (withDevice(parts.slice(at))) setChanged(turn);
        else over(true);
      }
    };

    const parts = voice ? requests(text) : pieces(text);
    if (!parts.length) return;
    now.current = mine;
    if (voice) void withTsumgi(parts, voice);
    else if (!withDevice(parts)) {
      now.current = null;
      return;
    }
    setReading(turn);
  }, [stop, voice]);

  // A reading goes on only with the voice it began with.
  const key = voice ? `${voice.model}\n${voice.name}` : "";
  useEffect(() => () => stop(), [key, stop]);

  return { device, ready: device || voice !== null, reading, waiting, failed, changed, start, stop };
}

function play(audio: HTMLAudioElement, sound: Blob, stopped: AbortSignal): Promise<void> {
  const url = URL.createObjectURL(sound);
  return new Promise<void>((resolve, reject) => {
    audio.onended = () => resolve();
    audio.onerror = () => reject(new Error("unplayable"));
    stopped.addEventListener("abort", () => resolve(), { once: true });
    audio.src = url;
    audio.play()?.catch(reject);
  }).finally(() => {
    audio.onended = audio.onerror = null;
    URL.revokeObjectURL(url);
  });
}

const CHOICE = "hiori.voice";

/** The voice chosen on this device; null: the device's own. */
export function useChosenVoice(): [Voice | null, (voice: Voice | null) => void] {
  const [chosen, setChosen] = useState<Voice | null>(null);
  useEffect(() => setChosen(readChoice()), []);
  const choose = useCallback((voice: Voice | null) => {
    setChosen(voice);
    try {
      if (voice) window.localStorage.setItem(CHOICE, JSON.stringify(voice));
      else window.localStorage.removeItem(CHOICE);
    } catch {
      // no storage: it is chosen until the page is closed
    }
  }, []);
  return [chosen, choose];
}

function readChoice(): Voice | null {
  try {
    const { model, name, credit } = JSON.parse(window.localStorage.getItem(CHOICE) ?? "null") ?? {};
    return typeof model === "string" && typeof name === "string" ? { model, name, credit: typeof credit === "string" ? credit : null } : null;
  } catch {
    return null;
  }
}

/** What the list calls a voice: the name that must be shown, and the voice's own where that is not enough. */
export function voiceLabel(voice: Voice, all: Voice[]): string {
  if (!voice.credit) return voice.name;
  return all.filter((other) => other.credit === voice.credit).length > 1 ? `${voice.credit}（${voice.name}）` : voice.credit;
}
