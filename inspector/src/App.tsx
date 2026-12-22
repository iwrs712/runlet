import { useCallback, useEffect, useRef, useState } from "react";
import { api, errorMessage } from "./api";
import { noticeText } from "./format";
import { consumeEventStream } from "./stream";
import type {
  ConnectionStatus,
  Conversation,
  LiveDeltas,
  Notice,
  RunletEvent,
  TurnInputPayload,
} from "./types";
import { Composer } from "./components/Composer";
import { ConversationHeader } from "./components/ConversationHeader";
import { Icon } from "./components/Icon";
import { InspectorPanel } from "./components/InspectorPanel";
import { Sidebar } from "./components/Sidebar";
import { Timeline } from "./components/Timeline";

function initialConversationId(): string | null {
  return new URLSearchParams(window.location.search).get("conversation");
}

function initialTheme(): "dark" | "light" {
  try {
    return window.localStorage.getItem("runlet-inspector-theme") === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export function App() {
  const [theme, setTheme] = useState<"dark" | "light">(initialTheme);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(initialConversationId);
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [events, setEvents] = useState<RunletEvent[]>([]);
  const [live, setLive] = useState<LiveDeltas | null>(null);
  const [connection, setConnection] = useState<ConnectionStatus>("idle");
  const [loadingConversation, setLoadingConversation] = useState(false);
  const [loadingList, setLoadingList] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<Notice | null>(null);
  const [selectedEvent, setSelectedEvent] = useState<RunletEvent | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [health, setHealth] = useState<"checking" | "online" | "offline">("checking");
  const [busy, setBusy] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);

  const cursorRef = useRef(0);
  const seenSeqRef = useRef<Set<number>>(new Set());

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem("runlet-inspector-theme", theme);
    } catch {
      // localStorage may be unavailable
    }
  }, [theme]);

  const refreshConversations = useCallback(async () => {
    setLoadingList(true);
    try {
      setConversations(await api.listConversations());
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    void refreshConversations();
    api
      .health()
      .then(() => setHealth("online"))
      .catch(() => setHealth("offline"));
  }, [refreshConversations]);

  useEffect(() => {
    if (!selectedId && conversations.length > 0) {
      setSelectedId(conversations[0].id);
    }
  }, [conversations, selectedId]);

  useEffect(() => {
    const url = new URL(window.location.href);
    if (selectedId) url.searchParams.set("conversation", selectedId);
    else url.searchParams.delete("conversation");
    window.history.replaceState(null, "", url);
  }, [selectedId]);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => {
      setNotice((current) => (current?.id === notice.id ? null : current));
    }, 7000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  // Load the selected conversation, its durable history, then follow the SSE tail.
  useEffect(() => {
    if (!selectedId) {
      setConversation(null);
      setEvents([]);
      setLive(null);
      setSelectedEvent(null);
      setConnection("idle");
      setLoadingConversation(false);
      return;
    }
    const controller = new AbortController();
    const abortSignal = controller.signal;
    let disposed = false;

    setConversation(null);
    setEvents([]);
    setLive(null);
    setSelectedEvent(null);
    setNotice(null);
    setError(null);
    setConnection("connecting");
    setLoadingConversation(true);
    cursorRef.current = 0;
    seenSeqRef.current = new Set();

    const applyFrame = (frame: RunletEvent) => {
      if (disposed) return;
      if (frame.seq != null) {
        if (seenSeqRef.current.has(frame.seq)) return;
        seenSeqRef.current.add(frame.seq);
        cursorRef.current = Math.max(cursorRef.current, frame.seq);
        setEvents((current) => {
          const next = [...current, frame];
          next.sort((a, b) => (a.seq ?? 0) - (b.seq ?? 0));
          return next;
        });
      }

      switch (frame.kind) {
        case "state": {
          setConversation((current) =>
            current
              ? {
                  ...current,
                  state: String(frame.data.state ?? current.state),
                  running_turn_id: (frame.data.running_turn_id as string | null) ?? null,
                  last_outcome: (frame.data.last_outcome as string | null) ?? null,
                  suspended_turn_id: (frame.data.suspended_turn_id as string | null) ?? null,
                }
              : current,
          );
          break;
        }
        case "delta.text": {
          const turnId = frame.turn_id ?? "";
          const text = String(frame.data.text ?? "");
          setLive((current) => {
            const base = current && current.turnId === turnId ? current : { turnId, text: "", reasoning: "" };
            return { ...base, text: base.text + text };
          });
          break;
        }
        case "delta.reasoning": {
          const turnId = frame.turn_id ?? "";
          const text = String(frame.data.text ?? "");
          setLive((current) => {
            const base = current && current.turnId === turnId ? current : { turnId, text: "", reasoning: "" };
            return { ...base, reasoning: base.reasoning + text };
          });
          break;
        }
        case "notice": {
          const code = String(frame.data.code ?? "notice");
          setNotice({
            id: Date.now() + Math.random(),
            text: noticeText(code, frame.data),
            tone: code === "turn_recovered" ? "info" : "warn",
          });
          break;
        }
        case "message": {
          setLive((current) => (current && current.turnId === (frame.turn_id ?? "") ? null : current));
          break;
        }
        case "turn.started": {
          const turnId = frame.turn_id;
          const payload = (frame.data.input ?? {}) as TurnInputPayload;
          const firstLine = typeof payload.text === "string" ? payload.text.trim().split("\n")[0].slice(0, 80) : "";
          setLive(null);
          setNotice(null);
          setConversation((current) =>
            current
              ? {
                  ...current,
                  state: "running",
                  running_turn_id: turnId,
                  last_outcome: null,
                  title:
                    current.title === "New conversation" && firstLine ? firstLine : current.title,
                }
              : current,
          );
          setConversations((list) =>
            list.map((item) =>
              item.id === selectedId
                ? {
                    ...item,
                    state: "running",
                    running_turn_id: turnId,
                    last_outcome: null,
                    title: item.title === "New conversation" && firstLine ? firstLine : item.title,
                  }
                : item,
            ),
          );
          break;
        }
        case "turn.ended": {
          const turnId = frame.turn_id;
          const outcome = String(frame.data.outcome ?? "");
          setLive(null);
          setConversation((current) =>
            current
              ? {
                  ...current,
                  state: outcome,
                  running_turn_id: null,
                  last_outcome: outcome,
                  suspended_turn_id: outcome === "awaiting_input" ? turnId : null,
                }
              : current,
          );
          setConversations((list) =>
            list.map((item) =>
              item.id === selectedId
                ? {
                    ...item,
                    state: outcome,
                    running_turn_id: null,
                    last_outcome: outcome,
                    suspended_turn_id: outcome === "awaiting_input" ? turnId : null,
                  }
                : item,
            ),
          );
          break;
        }
        default:
          break;
      }
    };

    const run = async () => {
      try {
        const [detail, initialEvents] = await Promise.all([
          api.getConversation(selectedId, abortSignal),
          api.loadAllEvents(selectedId, abortSignal),
        ]);
        if (disposed) return;
        setConversation(detail);
        setEvents(initialEvents);
        for (const event of initialEvents) {
          if (event.seq != null) seenSeqRef.current.add(event.seq);
        }
        cursorRef.current = initialEvents.reduce((max, event) => Math.max(max, event.seq ?? 0), 0);
        setLoadingConversation(false);

        let backoff = 400;
        while (!disposed && !abortSignal.aborted) {
          try {
            await consumeEventStream(selectedId, cursorRef.current, abortSignal, {
              onOpen: () => {
                if (disposed) return;
                setConnection("live");
                backoff = 400;
              },
              onFrame: applyFrame,
            });
            if (disposed || abortSignal.aborted) break;
            setConnection("reconnecting");
          } catch {
            if (disposed || abortSignal.aborted) break;
            setConnection("reconnecting");
          }
          await sleep(backoff);
          backoff = Math.min(backoff * 2, 5000);
        }
      } catch (loadError) {
        if (disposed || abortSignal.aborted) return;
        setLoadingConversation(false);
        setConnection("offline");
        setError(errorMessage(loadError));
      }
    };
    void run();
    return () => {
      disposed = true;
      controller.abort();
    };
  }, [selectedId, reloadKey]);

  const refreshConversation = useCallback(async () => {
    if (!selectedId) return;
    try {
      const detail = await api.getConversation(selectedId);
      setConversation(detail);
      setConversations((list) => list.map((item) => (item.id === detail.id ? detail : item)));
    } catch (err) {
      setError(errorMessage(err));
    }
  }, [selectedId]);

  const refreshAll = useCallback(() => {
    setReloadKey((key) => key + 1);
    void refreshConversations();
  }, [refreshConversations]);

  const selectConversation = useCallback((id: string) => {
    setSelectedId(id);
    setSidebarOpen(false);
  }, []);

  const createConversation = useCallback(async () => {
    setError(null);
    try {
      const created = await api.createConversation({});
      setConversations((current) => [created, ...current.filter((item) => item.id !== created.id)]);
      setSelectedId(created.id);
      setSidebarOpen(false);
    } catch (err) {
      setError(errorMessage(err));
    }
  }, []);

  const sendMessage = useCallback(
    async (text: string): Promise<boolean> => {
      if (!selectedId) return false;
      setError(null);
      try {
        if (conversation?.state === "running") {
          await api.steer(selectedId, text);
          setNotice({ id: Date.now(), text: "Message joined the running turn (steer)", tone: "info" });
        } else {
          const result = await api.submitTurn(selectedId, text);
          setConversation((current) =>
            current
              ? { ...current, state: "running", running_turn_id: result.turn_id, last_outcome: null }
              : current,
          );
          setConversations((list) =>
            list.map((item) =>
              item.id === selectedId
                ? { ...item, state: "running", running_turn_id: result.turn_id, last_outcome: null }
                : item,
            ),
          );
          setNotice(null);
        }
        return true;
      } catch (err) {
        setError(errorMessage(err));
        return false;
      }
    },
    [selectedId, conversation?.state],
  );

  const cancelTurn = useCallback(async () => {
    if (!selectedId) return;
    setError(null);
    setBusy(true);
    try {
      const result = await api.cancelTurn(selectedId);
      if (result.turn_id) {
        setNotice({
          id: Date.now(),
          text: `Cancellation recorded for turn ${result.turn_id.slice(0, 8)}`,
          tone: "warn",
        });
      } else if (conversation?.state === "awaiting_input") {
        setConversation((current) =>
          current ? { ...current, state: "cancelled", last_outcome: "cancelled", suspended_turn_id: null } : current,
        );
      }
      await refreshConversation();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, [selectedId, conversation?.state, refreshConversation]);

  const recoverStale = useCallback(async () => {
    setError(null);
    setBusy(true);
    try {
      const result = await api.recoverStale();
      setNotice({
        id: Date.now(),
        text: `Recovery pass claimed ${result.recovered} stale turn${result.recovered === 1 ? "" : "s"}`,
        tone: result.recovered > 0 ? "warn" : "info",
      });
      await refreshConversations();
      await refreshConversation();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }, [refreshConversations, refreshConversation]);

  const answerQuestion = useCallback((text: string) => sendMessage(text), [sendMessage]);

  return (
    <div className={`app-shell ${inspectorOpen ? "inspector-open" : ""}`}>
      <Sidebar
        conversations={conversations}
        selectedId={selectedId}
        loading={loadingList}
        health={health}
        theme={theme}
        open={sidebarOpen}
        onSelect={selectConversation}
        onCreate={() => void createConversation()}
        onRefresh={() => void refreshConversations()}
        onToggleTheme={() => setTheme((current) => (current === "dark" ? "light" : "dark"))}
        onClose={() => setSidebarOpen(false)}
      />
      {sidebarOpen && <div className="scrim" onClick={() => setSidebarOpen(false)} />}

      <main className="main-panel">
        {conversation ? (
          <>
            <ConversationHeader
              conversation={conversation}
              connection={connection}
              inspectorOpen={inspectorOpen}
              onCancel={() => void cancelTurn()}
              onRecover={() => void recoverStale()}
              onRefresh={refreshAll}
              onToggleInspector={() => setInspectorOpen((open) => !open)}
              onOpenSidebar={() => setSidebarOpen(true)}
              busy={busy}
            />
            {notice && (
              <div className={`notice-bar tone-${notice.tone}`}>
                <Icon name="activity" size={13} />
                <span>{notice.text}</span>
                <button type="button" className="icon-button subtle" onClick={() => setNotice(null)} aria-label="Dismiss notice">
                  <Icon name="x" size={12} />
                </button>
              </div>
            )}
            {error && (
              <div className="error-bar">
                <Icon name="alert" size={13} />
                <span>{error}</span>
                <button type="button" className="icon-button subtle" onClick={() => setError(null)} aria-label="Dismiss error">
                  <Icon name="x" size={12} />
                </button>
              </div>
            )}
            <Timeline
              conversation={conversation}
              events={events}
              live={live}
              loading={loadingConversation}
              selectedEvent={selectedEvent}
              onSelect={setSelectedEvent}
              onAnswer={answerQuestion}
            />
            <Composer state={conversation.state} disabled={loadingConversation} onSend={sendMessage} />
          </>
        ) : (
          <div className="main-empty">
            {error && (
              <div className="error-bar">
                <Icon name="alert" size={13} />
                <span>{error}</span>
                <button type="button" className="button ghost small" onClick={refreshAll}>
                  Retry
                </button>
              </div>
            )}
            {loadingConversation ? (
              <div className="timeline-placeholder">
                <span className="spinner" aria-hidden="true" />
                Loading conversation…
              </div>
            ) : (
              <div className="empty-hero">
                <div className="empty-icon">
                  <Icon name="spark" size={24} />
                </div>
                <h2>Runlet Inspector</h2>
                <p>
                  Inspect durable conversation events, live model deltas, tool calls and turn timings.
                  Pick a conversation on the left or create a new one.
                </p>
                <button type="button" className="button primary" onClick={() => void createConversation()}>
                  <Icon name="plus" size={14} />
                  New conversation
                </button>
              </div>
            )}
          </div>
        )}
      </main>

      <InspectorPanel
        open={inspectorOpen}
        event={selectedEvent}
        conversation={conversation}
        onClose={() => setInspectorOpen(false)}
      />
    </div>
  );
}
