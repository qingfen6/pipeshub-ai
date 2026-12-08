'use client';

import { Suspense } from 'react';
import ChatSidebar from '../../chat/sidebar';

export default function MemorySidebarSlot() {
  return (
    <Suspense>
      <ChatSidebar />
    </Suspense>
  );
}
