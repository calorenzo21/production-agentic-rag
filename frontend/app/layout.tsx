import type { Metadata } from "next";
import { Plus_Jakarta_Sans } from "next/font/google";
import "./globals.css";

const jakarta = Plus_Jakarta_Sans({
  variable: "--font-jakarta",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "arXiv Paper Curator",
  description: "Ask what the Papers the curator holds say.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${jakarta.variable} h-full bg-canvas antialiased scheme-dark`}
    >
      <body className="h-full font-sans text-white">{children}</body>
    </html>
  );
}
