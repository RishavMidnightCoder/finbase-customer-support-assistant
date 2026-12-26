const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export async function askQuestion(question, conversationId) {
  let response;
  try {
    response = await fetch(`${API_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: conversationId }),
    });
  } catch {
    throw new Error("Cannot reach the server. Please try again.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Request failed.");
  }
  return response.json();
}

export function resetConversation(conversationId) {
  return fetch(`${API_URL}/api/chat/${conversationId}`, { method: "DELETE" }).catch(() => {});
}