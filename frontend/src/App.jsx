import { useEffect, useRef, useState } from "react";
import Message from "./components/Message";
import { askQuestion, resetConversation } from "./services/api";
import "./App.css";

const SUGGESTIONS = [
  "What is the FD interest rate for senior citizens?",
  "When will a failed UPI payment be refunded?",
  "What is the personal loan foreclosure charge?",
  "What documents are needed for Video KYC?",
];

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [conversationId, setConversationId] = useState(() => crypto.randomUUID());
  const bottom = useRef(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading, error]);

  async function send(text) {
    const question = text.trim();
    if (!question || loading) return;
    setMessages((m) => [...m, { role: "user", text: question }]);
    setInput("");
    setError("");
    setLoading(true);
    try {
      const data = await askQuestion(question, conversationId);
      setMessages((m) => [
        ...m,
        { role: "assistant", text: data.answer, sources: data.sources, grounded: data.grounded },
      ]);
    } catch (err) {
      setError(err.message);
      setInput(question);
    } finally {
      setLoading(false);
    }
  }

  function newChat() {
    resetConversation(conversationId);
    setConversationId(crypto.randomUUID());
    setMessages([]);
    setError("");
  }

  return (
    <div className="app">
      <header>
        <div>
          <h1>FinBase Support</h1>
          <p>Answers from official FinBase policy documents</p>
        </div>
        <button onClick={newChat} disabled={loading}>New chat</button>
      </header>

      <main>
        {messages.length === 0 && (
          <div className="suggestions">
            <h2>How can we help you?</h2>
            {SUGGESTIONS.map((s) => (
              <button key={s} onClick={() => send(s)}>{s}</button>
            ))}
          </div>
        )}
        {messages.map((m, i) => <Message key={i} {...m} />)}
        {loading && <div className="message assistant">Searching the documents…</div>}
        {error && <div className="error" role="alert">{error}</div>}
        <div ref={bottom} />
      </main>

      <form
        onSubmit={(e) => {
          e.preventDefault();
          send(input);
        }}
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask your question…"
          aria-label="Your question"
          maxLength={500}
        />
        <button disabled={loading || !input.trim()}>Send</button>
      </form>
    </div>
  );
}