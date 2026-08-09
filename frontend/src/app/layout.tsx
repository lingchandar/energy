import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'QuantAlpha AI',
  description: 'AI-powered quantitative investment research for Indian equities.',
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-void font-body text-text-primary antialiased">{children}</body>
    </html>
  );
}
