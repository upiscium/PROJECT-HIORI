import { useCallback, useEffect, useRef, useState } from "react";

/** Reads a reply aloud with a Japanese voice of the device itself.  A voice that the browser says works over the network
 *  (localService is false) is never used, so the words are not sent to anyone; without a voice there is nothing to press. */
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

const engine = () => (typeof window !== "undefined" && typeof SpeechSynthesisUtterance !== "undefined" ? window.speechSynthesis : undefined);

export type ReadAloud = {
  ready: boolean;
  reading: number | null; // the turn being read
  failed: number | null; // the turn that the device could not read
  start: (turn: number, text: string) => void;
  stop: (turn?: number) => void;
};

export function useReadAloud(): ReadAloud {
  const [ready, setReady] = useState(false);
  const [reading, setReading] = useState<number | null>(null);
  const [failed, setFailed] = useState<number | null>(null);
  // The reading going on.  Its utterances are held here: Safari drops one that nobody holds, and its end is then never told.
  const now = useRef<{ turn: number; held: SpeechSynthesisUtterance[] } | null>(null);

  const stop = useCallback((turn?: number) => {
    if (!now.current || (turn !== undefined && now.current.turn !== turn)) return;
    now.current = null;
    setReading(null);
    engine()?.cancel();
  }, []);

  useEffect(() => {
    const synth = engine();
    if (!synth) return;
    // Some browsers fill the list a moment later, and then say so.
    const look = () => setReady(japaneseVoice(synth.getVoices()) !== null);
    const leave = () => stop(); // the browser would go on reading after a reload
    look();
    synth.addEventListener?.("voiceschanged", look);
    window.addEventListener("pagehide", leave);
    return () => {
      synth.removeEventListener?.("voiceschanged", look);
      window.removeEventListener("pagehide", leave);
      stop();
    };
  }, [stop]);

  const start = useCallback((turn: number, text: string) => {
    const synth = engine();
    if (!synth) return;
    stop();
    setFailed(null);
    // Chosen at the press, never left to the browser: its own choice could be a voice over the network.
    const voice = japaneseVoice(synth.getVoices());
    if (!voice) {
      setReady(false);
      return;
    }
    const parts = pieces(text);
    if (!parts.length) return;
    const mine = { turn, held: [] as SpeechSynthesisUtterance[] };
    const over = (bad: boolean) => {
      if (now.current !== mine) return; // stopped, or another reply is being read
      stop();
      if (bad) setFailed(turn);
    };
    mine.held = parts.map((part, index) => {
      const piece = new SpeechSynthesisUtterance(part);
      piece.voice = voice;
      piece.lang = voice.lang;
      piece.onerror = () => over(true);
      if (index === parts.length - 1) piece.onend = () => over(false);
      return piece;
    });
    now.current = mine;
    setReading(turn);
    for (const piece of mine.held) synth.speak(piece);
  }, [stop]);

  return { ready, reading, failed, start, stop };
}
