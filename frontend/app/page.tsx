import { ConversationList } from "@/components/conversation-list";
import { ConversationPanel } from "@/components/conversation-panel";
import { Glow } from "@/components/glow";

export default function Page() {
  return (
    <div className="relative isolate flex h-dvh gap-5 overflow-hidden p-5 lg:gap-6 lg:p-7">
      <Glow className="-top-32 -left-32 size-96 bg-[#7b9b52]/30 blur-[100px]" />
      <ConversationList />
      <ConversationPanel />
    </div>
  );
}
