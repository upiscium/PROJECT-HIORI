import type { Metadata } from "next";
import Script from "next/script";
import type { ReactNode } from "react";
import { QueryProvider } from "@/components/query-provider";
import { Views } from "@/components/views";
import "../../public/sky/sky.css";
import "./globals.css";
import "@/components/ui/styles.css";

export const metadata: Metadata = {
  title: "HIORI",
  description: "灯織（HIORI）の画面",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="ja">
      <body>
        <QueryProvider>
          <div className="app">
            <header className="rail"><h1>HIORI</h1><Views /></header>
            <main>{children}</main>
          </div>
        </QueryProvider>
        {/* Puts the sky into body once, after React has taken over the page. This layout stays when the page changes, so the
            sky does too. Served as it is, with the licence note at its head. */}
        <Script src="/sky/sky.js" strategy="afterInteractive" />
      </body>
    </html>
  );
}
