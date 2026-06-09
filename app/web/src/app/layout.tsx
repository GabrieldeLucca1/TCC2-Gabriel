import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "Cloud Calculator — Compare preços de VMs entre AWS, Azure e GCP",
  description:
    "Calculadora multi-cloud que compara preços de máquinas virtuais entre provedores (AWS, Azure, GCP), com ranking e análise de custo-benefício assistidos por machine learning.",
  keywords: [
    "cloud", "calculator", "preços", "AWS", "Azure", "GCP",
    "máquinas virtuais", "comparação", "machine learning", "TCC",
  ],
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="pt-BR"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="min-h-full flex flex-col">{children}</body>
    </html>
  );
}
