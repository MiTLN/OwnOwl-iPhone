<p align="center"><img src="icon.png" width="120" alt="OwnOwl"></p>

# OwnOwl - a private AI chat that runs on your iPhone

OwnOwl runs a large language model **entirely on your iPhone**. No internet is
used for chatting, and your conversations never leave your device. It speaks
several languages, remembers facts about you only when you confirm them, and
chats in a familiar messenger-style interface.

> **Free for personal and other non-commercial use. Businesses need a paid
> license.** The full source code is here under the PolyForm Noncommercial
> License - see [LICENSE.md](LICENSE.md) and [COMMERCIAL.md](COMMERCIAL.md).
> There is no expiry date: builds run indefinitely.

---

## What's new in v0.3

- **Faster first answer in a new chat.** Your documents and old conversations are
  no longer pulled into every question - the assistant answers a simple question
  right away.
- **Memory only when you ask.** The assistant knows it has memory and looks into
  past chats or documents only when you ask it to remember something; a new chat
  starts clean.
- **Documents stay in their chat.** A file you attach is used in that chat and is
  not mixed into other chats unless you ask to recall it.
- **Your profile is the base.** The assistant takes its name, style and what it
  knows about you from **Settings → Companion**.
- **Better chat titles** - based on what the conversation is about.
- **Fixes:** saved conversations are restored reliably after the app was in the
  background.

## What's new in v0.2

- **Much faster first reply.** The app warms up when it loads and remembers each
  conversation, so reopening a chat and asking again answers almost instantly
  instead of re-reading the whole history.
- **Answer length & "Continue".** Longer answers by default, and a **Continue**
  button to extend a reply that reached its length limit.
- **Clearer status while answering:** *thinking…* then *typing…*, with a spinner
  while the model is thinking.
- **Lighter on memory.** When you leave the app it frees the model from memory
  and reloads it when you come back.
- **Memory about you.** It can remember facts about you - only the ones you
  confirm - and use them in later answers.
- **Stability fixes:** no more crashes when the app goes to the background or on
  long answers; smoother scrolling when you send a message.

---

## Requirements

- **An iPhone with 6 GB of RAM or more.** This is required. Examples that work:
  iPhone 12 Pro, **13 Pro**, 14 / 14 Plus / 14 Pro / Pro Max, 15 and newer,
  and iPads with an M1 chip or newer.
  Phones with 4 GB of RAM (e.g. the regular iPhone 11, 12, 13) are **not**
  supported and the larger models will not fit.
- **iOS 17 or newer.**
- **Free storage** for the model you choose: about 6 GB (GigaChat), 9 GB (Ling),
  or 14 GB (Gemma). Download over Wi-Fi.
- A **Mac or Windows PC** is needed once, to install the app (see below).

Speed depends on the phone. On an iPhone 13 Pro: GigaChat ~7 words/second,
Ling ~12, Gemma ~3. Newer phones with 8 GB of RAM are faster.

---

## How to install

Apple does not allow installing an app straight from GitHub. You install the
`.ipa` file from the [Releases](../../releases) page with a free tool that signs
it with **your own Apple ID**. The app is not jailbroken and needs no special
account. Pick one of the two methods.

### Option A - AltStore (recommended; re-signs itself automatically)

1. On your computer, install **AltServer** from https://altstore.io and run it.
2. Connect your iPhone by cable, or keep it on the same Wi-Fi as the computer.
3. In AltServer, choose **Install AltStore** onto your iPhone and sign in with
   your Apple ID (a free account is fine).
4. On the iPhone, open **Settings → General → VPN & Device Management**, tap your
   Apple ID under *Developer App*, and tap **Trust**.
5. Download `OwnOwl.ipa` from the [Releases](../../releases) page onto the iPhone
   (or the computer).
6. Open the **AltStore** app on the iPhone → **My Apps** → **+** → pick
   `OwnOwl.ipa`.
7. **Turn on Developer Mode** when iOS asks: **Settings → Privacy & Security →
   Developer Mode → On**, then restart.

AltStore can refresh the app automatically while your computer is on the same
network, so you rarely have to repeat this.

### Option B - Sideloadly (one-off install)

1. Install **Sideloadly** from https://sideloadly.io on your Mac or PC and open it.
2. Connect the iPhone by cable.
3. Drag `OwnOwl.ipa` into Sideloadly, enter your Apple ID, and click **Start**.
4. On the iPhone: **Settings → General → VPN & Device Management** → tap your
   Apple ID → **Trust**.
5. **Settings → Privacy & Security → Developer Mode → On**, then restart.

### The 7-day note (free Apple ID)

Apps signed with a **free** Apple ID stop opening after **7 days** - this is an
Apple limit, not OwnOwl. Just reinstall with the same steps; AltStore can do it
for you automatically. Your chats and downloaded models stay on the phone.

---

## First launch

1. Open OwnOwl. It asks you to **pick a model** and downloads it from Hugging
   Face. The download runs in the background (keep the app installed; use Wi-Fi
   for the big models).
2. When it is ready, start chatting. Everything runs on the phone, offline.
3. You can add or remove models any time in **Settings → Download or delete
   models**.

---

## Privacy

Your chats are processed and stored **only on your iPhone**. OwnOwl does not send
your messages anywhere. The only network use is downloading the model files you
choose, from Hugging Face.

---

## Feedback

Found a bug or have an idea? Please open an
[Issue](../../issues) - measurements from your device (model, phone, speed) are
especially welcome.

---

## Build from source

1. Open `LingChat/LingChat.xcodeproj` in Xcode 16 or newer (iOS 17+ target).
2. Select your own team under *Signing & Capabilities* and a connected iPhone
   (6 GB RAM or more), then run. Swift packages (MLX) are fetched automatically.
3. `FlashBench/` is a small storage benchmark app; `tools/` has the scripts that
   prepare model files for the phone.

The same engine for Mac, with an OpenAI-compatible server, is at
https://github.com/MiTLN/OwnOwl-Mac

---

## License

The source code is **source-available**: free for non-commercial use under the
[PolyForm Noncommercial License 1.0.0](LICENSE.md). Any business or commercial
use needs a paid license - see [COMMERCIAL.md](COMMERCIAL.md). Third-party
libraries and the AI models have their own licenses - see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

(c) 2026 Mihhail (github.com/MiTLN).
