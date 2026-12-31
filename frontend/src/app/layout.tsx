import type { Metadata } from "next";
import type { ReactNode } from "react";
import { QueryProvider } from "@/components/query-provider";
import { Views } from "@/components/views";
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
      </body>
    </html>
  );
}
