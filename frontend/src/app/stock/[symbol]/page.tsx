import Link from 'next/link';

export default function StockDetailPage({ params }: { params: { symbol: string } }) {
  return (
    <div className="flex min-h-screen flex-col items-center justify-center p-8 text-center">
      <div className="flex max-w-md flex-col gap-6 rounded border border-hairline bg-surface p-8 shadow-lg">
        <div className="flex flex-col gap-2">
          <span className="font-mono text-sm text-text-muted">TICKER</span>
          <h1 className="font-display text-4xl font-bold tracking-tight text-text-primary">
            {params.symbol}
          </h1>
        </div>
        
        <p className="text-sm text-text-secondary">
          The detailed analysis page for this stock is currently under construction.
          Check back soon for deep technical indicators, explainable AI rationales, and fundamental breakdowns.
        </p>
        
        <Link 
          href="/dashboard"
          className="mt-4 rounded bg-raised px-4 py-2 font-mono text-sm text-text-primary transition-colors hover:bg-hairline focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus"
        >
          ← Back to Dashboard
        </Link>
      </div>
    </div>
  );
}
