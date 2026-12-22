import type { Conversation } from "../types";
import { outcomeTone, relativeTime, shortId } from "../format";
import { Icon } from "./Icon";

interface SidebarProps {
  conversations: Conversation[];
  selectedId: string | null;
  loading: boolean;
  health: "checking" | "online" | "offline";
  theme: "dark" | "light";
  open: boolean;
  onSelect: (id: string) => void;
  onCreate: () => void;
  onRefresh: () => void;
  onToggleTheme: () => void;
  onClose: () => void;
}

function connectionLabel(health: SidebarProps["health"]): string {
  if (health === "online") return "API online";
  if (health === "offline") return "API offline";
  return "Checking API…";
}

export function Sidebar({
  conversations,
  selectedId,
  loading,
  health,
  theme,
  open,
  onSelect,
  onCreate,
  onRefresh,
  onToggleTheme,
  onClose,
}: SidebarProps) {
  return (
    <aside className={`sidebar ${open ? "is-open" : ""}`} aria-label="Conversations">
      <div className="brand">
        <div className="brand-mark" aria-hidden="true">
          <Icon name="spark" size={16} />
        </div>
        <div className="brand-text">
          <strong>Runlet</strong>
          <span>Inspector</span>
        </div>
        <button
          type="button"
          className="icon-button"
          onClick={onToggleTheme}
          title={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          aria-label="Toggle theme"
        >
          <Icon name={theme === "dark" ? "sun" : "moon"} />
        </button>
        <button type="button" className="icon-button sidebar-close" onClick={onClose} aria-label="Close sidebar">
          <Icon name="x" />
        </button>
      </div>

      <button type="button" className="new-conversation" onClick={onCreate}>
        <Icon name="plus" size={15} />
        New conversation
      </button>

      <div className="sidebar-section-head">
        <span>Conversations</span>
        <button
          type="button"
          className="icon-button subtle"
          onClick={onRefresh}
          title="Refresh conversations"
          aria-label="Refresh conversations"
          disabled={loading}
        >
          <Icon name="refresh" size={13} className={loading ? "spin" : undefined} />
        </button>
      </div>

      <div className="conversation-list">
        {conversations.length === 0 && !loading && (
          <div className="sidebar-empty">No conversations yet. Create one to start inspecting turns.</div>
        )}
        {conversations.map((item) => {
          const tone = outcomeTone(item.state);
          const isActive = item.id === selectedId;
          return (
            <button
              key={item.id}
              type="button"
              className={`conversation-item ${isActive ? "is-selected" : ""}`}
              onClick={() => onSelect(item.id)}
            >
              <span className={`state-dot tone-${tone}`} aria-hidden="true" />
              <span className="conversation-main">
                <span className="conversation-title">{item.title || "Untitled conversation"}</span>
                <span className="conversation-meta">
                  <code>{shortId(item.id, 12)}</code>
                  <span>{relativeTime(item.updated_at || item.created_at)}</span>
                </span>
              </span>
            </button>
          );
        })}
      </div>

      <footer className="sidebar-footer">
        <span className={`health-dot health-${health}`} aria-hidden="true" />
        <span>{connectionLabel(health)}</span>
        <span className="sidebar-version">v0.1</span>
      </footer>
    </aside>
  );
}

