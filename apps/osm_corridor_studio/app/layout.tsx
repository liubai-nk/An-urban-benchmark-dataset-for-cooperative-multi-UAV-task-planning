import type { Metadata } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'OSM Corridor Studio',
  description:
    'Design, validate, and export UAV corridor networks on an OpenStreetMap reference map.',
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
