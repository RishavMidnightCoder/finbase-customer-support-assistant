export default function Message({ role, text, sources = [], grounded }) {
  return (
    <div className={`message ${role} ${grounded === false ? "unknown" : ""}`}>
      <p>{text}</p>
      {sources.length > 0 && (
        <ul className="sources">
          {sources.map((s) => (
            <li key={s.id}>
              <strong>[{s.id}] {s.document}, page {s.page}</strong>
              <span>{s.section.replace(/\s*\(Items.*$/, "")}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}