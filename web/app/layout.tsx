import type { Metadata } from "next";
import { Inter, Geist_Mono } from "next/font/google";
import Link from "next/link";
import "./globals.css";

const inter = Inter({
  variable: "--font-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "PaperLens",
  description: "RAG-powered scientific paper review with traceable retrieval",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">
        <header className="sticky top-0 z-20 border-b border-[var(--line-soft)] bg-[color-mix(in_srgb,var(--bg)_80%,transparent)] backdrop-blur-xl">
          <div className="mx-auto max-w-6xl px-5 h-14 flex items-center gap-3">
            <Link href="/" className="flex items-center gap-2.5 font-semibold tracking-tight">
              <span
                className="grid place-items-center w-7 h-7 rounded-lg text-sm font-bold"
                style={{
                  background: "var(--lime)",
                  color: "var(--on-lime)",
                  boxShadow: "0 4px 14px rgba(79,142,247,0.35)",
                }}
              >
                ◎
              </span>
              PaperLens
            </Link>
            <span className="text-[var(--fg-dim)] text-sm hidden sm:inline">
              RAG paper review
            </span>
          </div>
        </header>
        <main className="relative z-[1] flex-1 mx-auto w-full max-w-6xl px-5 py-8">
          {children}
        </main>
      </body>
    </html>
  );
}
