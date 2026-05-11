'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Loader2, LogOut, Mic, MicOff, Pause, Play, RotateCcw, Type } from 'lucide-react';
import {
  useAgent,
  useLocalParticipant,
  useSessionContext,
  useTranscriptions,
} from '@livekit/components-react';
import { Button } from '@/components/ui/button';
import type { Script } from '@/hooks/use-scripts';
import { cn } from '@/lib/shadcn/utils';
import {
  INITIAL_TRACKER_STATE,
  type TrackerState,
  advanceTracker,
  setCursor,
  skipBacklog,
  tokenizeScript,
  tokenizeSpoken,
} from '@/lib/teleprompter/position-tracker';

interface PrompterViewProps {
  script: Script;
  onExit: () => void;
}

const MIN_FONT_PX = 24;
const MAX_FONT_PX = 96;
const FONT_STEP_PX = 4;
const DEFAULT_FONT_PX = 48;
const READING_LINE_FRACTION = 1 / 3;

export function PrompterView({ script, onExit }: PrompterViewProps) {
  const session = useSessionContext();
  const agent = useAgent();
  const { localParticipant, isMicrophoneEnabled } = useLocalParticipant();

  const transcriptions = useTranscriptions(
    localParticipant ? { participantIdentities: [localParticipant.identity] } : undefined
  );

  const scriptTokens = useMemo(() => tokenizeScript(script.content), [script.content]);

  const [tracker, setTracker] = useState<TrackerState>(INITIAL_TRACKER_STATE);
  const [paused, setPaused] = useState(false);
  const [fontSize, setFontSize] = useState(DEFAULT_FONT_PX);
  const [hasHeardSpeech, setHasHeardSpeech] = useState(false);

  const containerRef = useRef<HTMLDivElement>(null);
  const activeSpanRef = useRef<HTMLSpanElement>(null);

  const spokenWords = useMemo(() => {
    const text = transcriptions.map((t) => t.text).join(' ');
    return tokenizeSpoken(text);
  }, [transcriptions]);

  useEffect(() => {
    if (spokenWords.length > 0) setHasHeardSpeech(true);
  }, [spokenWords.length]);

  useEffect(() => {
    setTracker((prev) => {
      if (paused) {
        // Hold cursor, but rebase consumed count so we drop the backlog on resume.
        return skipBacklog(prev, spokenWords);
      }
      return advanceTracker(prev, scriptTokens, spokenWords);
    });
  }, [spokenWords, scriptTokens, paused]);

  // Reset cursor when the script changes (shouldn't happen mid-session, but safe).
  useEffect(() => {
    setTracker(INITIAL_TRACKER_STATE);
  }, [script.id]);

  // Start the session on mount, end on unmount.
  useEffect(() => {
    let cancelled = false;
    const doStart = async () => {
      if (session.isConnected) return;
      try {
        await session.start();
      } catch (err) {
        if (!cancelled) console.error('Failed to start session', err);
      }
    };
    doStart();
    return () => {
      cancelled = true;
      session.end().catch(() => {});
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Auto-scroll so the active word sits on the reading line (top third).
  useEffect(() => {
    const container = containerRef.current;
    const activeSpan = activeSpanRef.current;
    if (!container || !activeSpan) return;

    const containerTop = container.getBoundingClientRect().top;
    const spanTop = activeSpan.getBoundingClientRect().top;
    const offsetWithinContainer = spanTop - containerTop + container.scrollTop;
    const target = offsetWithinContainer - container.clientHeight * READING_LINE_FRACTION;
    container.scrollTo({ top: Math.max(0, target), behavior: 'smooth' });
  }, [tracker.cursor]);

  const handleRestart = useCallback(() => {
    setTracker((prev) => setCursor(prev, 0, spokenWords.length));
    if (containerRef.current) {
      containerRef.current.scrollTo({ top: 0, behavior: 'smooth' });
    }
  }, [spokenWords.length]);

  const handleJumpTo = useCallback(
    (index: number) => {
      setTracker((prev) => setCursor(prev, index, spokenWords.length));
    },
    [spokenWords.length]
  );

  const handleTogglePause = useCallback(() => setPaused((p) => !p), []);
  const handleFontSmaller = useCallback(
    () => setFontSize((s) => Math.max(MIN_FONT_PX, s - FONT_STEP_PX)),
    []
  );
  const handleFontLarger = useCallback(
    () => setFontSize((s) => Math.min(MAX_FONT_PX, s + FONT_STEP_PX)),
    []
  );

  const toggleMic = useCallback(() => {
    if (!localParticipant) return;
    localParticipant.setMicrophoneEnabled(!isMicrophoneEnabled).catch((err) => {
      console.error('Failed to toggle microphone', err);
    });
  }, [localParticipant, isMicrophoneEnabled]);

  const statusText = (() => {
    if (!session.isConnected) return 'Connecting…';
    if (agent.state === 'failed') return 'Agent failed to connect';
    if (!hasHeardSpeech) return 'Calibrating — start reading when you are ready';
    if (paused) return 'Paused';
    if (!isMicrophoneEnabled) return 'Microphone muted';
    return 'Listening';
  })();

  const statusTone: 'neutral' | 'active' | 'warn' =
    !session.isConnected || !hasHeardSpeech
      ? 'neutral'
      : paused || !isMicrophoneEnabled || agent.state === 'failed'
        ? 'warn'
        : 'active';

  return (
    <div className="bg-background fixed inset-0 flex flex-col">
      {/* Reading line indicator */}
      <div
        aria-hidden
        className="border-primary/60 pointer-events-none absolute inset-x-0 z-10 border-t-2"
        style={{ top: `${READING_LINE_FRACTION * 100}%` }}
      />

      {/* Script surface */}
      <div
        ref={containerRef}
        className="flex-1 overflow-y-auto scroll-smooth px-6 py-24 [scrollbar-width:none] md:px-16 [&::-webkit-scrollbar]:hidden"
      >
        <div
          className="mx-auto max-w-4xl leading-snug whitespace-pre-wrap"
          style={{ fontSize: `${fontSize}px` }}
        >
          {scriptTokens.length === 0 ? (
            <p className="text-muted-foreground text-base">This script is empty.</p>
          ) : (
            scriptTokens.map((tok) => {
              const isActive = tok.index === tracker.cursor;
              const isPast = tok.index < tracker.cursor;
              return (
                <span
                  key={tok.index}
                  ref={isActive ? activeSpanRef : undefined}
                  onDoubleClick={() => handleJumpTo(tok.index)}
                  title="Double-click to jump here"
                  className={cn(
                    'cursor-pointer transition-colors duration-150 select-none',
                    isActive && 'text-primary font-semibold',
                    isPast && 'text-muted-foreground/50',
                    !isActive && !isPast && 'text-foreground'
                  )}
                >
                  {tok.leading}
                  {tok.raw}
                </span>
              );
            })
          )}
        </div>
      </div>

      {/* Control bar */}
      <div className="border-border bg-background/90 relative z-20 flex items-center justify-between gap-3 border-t px-4 py-3 backdrop-blur md:px-6">
        <div className="flex min-w-0 items-center gap-3">
          <StatusDot tone={statusTone} pulsing={statusTone === 'active'} />
          <div className="min-w-0">
            <div className="truncate text-sm font-medium">{script.name}</div>
            <div className="text-muted-foreground truncate text-xs">
              {statusText}
              {!hasHeardSpeech && session.isConnected && (
                <Loader2 className="ml-1 inline size-3 animate-spin" />
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1 md:gap-2">
          <Button
            size="icon-sm"
            variant="ghost"
            onClick={handleFontSmaller}
            aria-label="Decrease font size"
            title="Smaller"
            disabled={fontSize <= MIN_FONT_PX}
          >
            <Type className="scale-75" />
          </Button>
          <Button
            size="icon-sm"
            variant="ghost"
            onClick={handleFontLarger}
            aria-label="Increase font size"
            title="Larger"
            disabled={fontSize >= MAX_FONT_PX}
          >
            <Type />
          </Button>
          <Button
            size="icon-sm"
            variant="ghost"
            onClick={handleRestart}
            aria-label="Restart from top"
            title="Restart"
          >
            <RotateCcw />
          </Button>
          <Button
            size="icon-sm"
            variant="ghost"
            onClick={toggleMic}
            aria-label={isMicrophoneEnabled ? 'Mute microphone' : 'Unmute microphone'}
            title={isMicrophoneEnabled ? 'Mute' : 'Unmute'}
          >
            {isMicrophoneEnabled ? <Mic /> : <MicOff className="text-destructive" />}
          </Button>
          <Button size="sm" variant={paused ? 'default' : 'secondary'} onClick={handleTogglePause}>
            {paused ? (
              <>
                <Play /> Resume
              </>
            ) : (
              <>
                <Pause /> Pause
              </>
            )}
          </Button>
          <Button size="sm" variant="ghost" onClick={onExit}>
            <LogOut /> Exit
          </Button>
        </div>
      </div>
    </div>
  );
}

function StatusDot({ tone, pulsing }: { tone: 'neutral' | 'active' | 'warn'; pulsing?: boolean }) {
  const color =
    tone === 'active' ? 'bg-primary' : tone === 'warn' ? 'bg-amber-500' : 'bg-muted-foreground/60';
  return (
    <span className="relative inline-flex size-2.5 shrink-0">
      {pulsing && (
        <span className={cn('absolute inset-0 animate-ping rounded-full opacity-75', color)} />
      )}
      <span className={cn('relative inline-flex size-2.5 rounded-full', color)} />
    </span>
  );
}
