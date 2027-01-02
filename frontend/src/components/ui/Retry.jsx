export default function Retry({ onClick }) {
  return <button type="button" onClick={() => onClick()} className="font-semibold text-accent underline underline-offset-4 focus-ring rounded">Try again</button>;
}
