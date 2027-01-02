import { useState } from 'react';
import { ChevronDown, LogIn, LogOut, Trophy } from 'lucide-react';
import { SignInDialog, useAccount, useSignOut } from '../arena/Account';
import Avatar from '../arena/Avatar';
import { Notice } from '../arena/bits';
import Menu, { Item } from '../terminal/Menu';

/** The end of the top bar: who is playing, guest or signed in, or the way in. `go` opens a page. */
export default function AccountMenu({ go }) {
  const account = useAccount();
  const [signing, setSigning] = useState(false);
  const [signOut, error] = useSignOut();
  if (!account) return null;

  const dialog = signing && <SignInDialog clientId={account.google_client_id} onClose={() => setSigning(false)} onDone={() => setSigning(false)} />;
  if (!account.player) {
    if (!account.google_client_id) return null;
    return (
      <>
        <button type="button" onClick={() => setSigning(true)} className="h-9 px-4 rounded border border-white/35 text-[15px] font-semibold whitespace-nowrap hover:border-white transition-colors focus:outline-none focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white">Sign in</button>
        {dialog}
      </>
    );
  }

  const { player, picture, email, signed_in: signedIn } = account;
  const face = (size) => <Face key={picture} picture={picture} id={player.id} className={size} />;
  return (
    <>
    <Menu
      label={`Your account: ${player.name}${signedIn ? '' : ', guest'}`}
      className="!flex items-center gap-2 h-11 pl-1.5 pr-2 !text-white hover:!bg-white/10 !outline-white"
      panel="w-[240px] font-sans text-arena-text"
      button={<>{face('w-8 h-8')}<span className="max-w-[4.25rem] max-[359px]:hidden sm:max-w-[6rem] lg:max-w-[10rem] text-left leading-tight"><span className="block truncate text-[15px] font-semibold">{player.name}</span>{!signedIn && <span className="block text-xs text-white/75">Guest</span>}</span><ChevronDown aria-hidden="true" className="w-4 h-4 shrink-0 opacity-75" /></>}
    >
      {(close) => (
        <>
          <div className="px-3 pt-1.5 pb-3 mb-1.5 border-b border-arena-line flex items-center gap-3">{face('w-10 h-10')}<div className="min-w-0"><p className="truncate font-semibold">{player.name}</p><p className="truncate text-sm text-arena-muted" title={email || undefined}>{signedIn ? email : 'Only in this browser'}</p></div></div>
          <Item icon={<Trophy className="w-4 h-4" strokeWidth={1.5} />} onClick={() => { close(); go('challenge/me'); }}>My record</Item>
          {!signedIn && account.google_client_id && <Item icon={<LogIn className="w-4 h-4" strokeWidth={1.5} />} onClick={() => { close(); setSigning(true); }}>Sign in to save it</Item>}
          {signedIn && <Item icon={<LogOut className="w-4 h-4" strokeWidth={1.5} />} onClick={async () => { if (await signOut()) { close(); if (window.location.hash.startsWith('#challenge')) go('challenge'); } }}>Sign out</Item>}
          {error && <div className="p-2"><Notice>{error}</Notice></div>}
        </>
      )}
    </Menu>
    {dialog}
    </>
  );
}

/** Their Google picture, or their player's portrait when there is none or it won't load. */
function Face({ picture, id, className }) {
  const [broken, setBroken] = useState(false);
  if (!picture || broken) return <Avatar id={id} className={className} />;
  // Google refuses its pictures to some pages unless the page's address is left out.
  return <img src={picture} alt="" referrerPolicy="no-referrer" onError={() => setBroken(true)} className={`${className} shrink-0 rounded-full object-cover`} />;
}
