import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Review Intelligence",
  description: "Amazon customer review sentiment analysis and insights",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
