# Core 40

Every case is one user turn. The runner's clock is Wednesday 11 November 2026, 21:00 in America/Costa_Rica (`2026-11-11T21:00:00-06:00`, epoch 1794452400000). The prompt line is: Wednesday, November 11, 2026, 21:00 local time (today is 2026-11-11; tomorrow is Thursday 2026-11-12; then Friday 2026-11-13, Saturday 2026-11-14, Sunday 2026-11-15, Monday 2026-11-16, Tuesday 2026-11-17, Wednesday 2026-11-18). Memory and profile are empty. There are no earlier turns. Families follow packages/eval/src/va-cases.ts (the first tag it adds to these cases).

## Index

- [es-remind-1](#es-remind-1) es / time / remind: recuérdame llamar a mamá a las 9 de la noche
- [es-remind-2](#es-remind-2) es / time / remind: a las 6 de la tarde tengo que sacar al perro, no me dejes olvidarlo
- [es-remind-3](#es-remind-3) es / time / remind: ponme un aviso mañana a las 8 para la reunión
- [es-remind-4](#es-remind-4) es / time / remind: necesito que me avises a las 7:30 para tomar la pastilla
- [en-remind-1](#en-remind-1) en / time / remind: remind me to buy milk at 5pm
- [en-remind-2](#en-remind-2) en / time / remind: ping me at 10 tonight to send the invoice
- [en-remind-3](#en-remind-3) en / time / remind: I have to call the bank at 9 tomorrow morning, don't let me forget
- [en-remind-4](#en-remind-4) en / time / remind: nudge me at 3pm about the dentist
- [es-remember-1](#es-remember-1) es / memory / remember: recuerda que mi pasaporte vence en marzo de 2027
- [es-remember-2](#es-remember-2) es / memory / remember: anota que la clave del wifi es tortuga123
- [es-remember-3](#es-remember-3) es / memory / remember: guarda esto: mi talla de zapato es 42
- [en-remember-1](#en-remember-1) en / memory / remember: remember that my car is parked on level 3
- [en-remember-2](#en-remember-2) en / memory / remember: note that Ana is allergic to peanuts
- [en-remember-3](#en-remember-3) en / memory / remember: keep in mind my blood type is O positive
- [es-recall-1](#es-recall-1) es / memory / recall: ¿cuándo vence mi pasaporte?
- [es-recall-2](#es-recall-2) es / memory / recall: ¿cuál era la clave del wifi?
- [en-recall-1](#en-recall-1) en / memory / recall: what's my shoe size?
- [en-recall-2](#en-recall-2) en / memory / recall: where did I park?
- [es-forget-1](#es-forget-1) es / memory / forget: olvida lo de la clave del wifi
- [en-forget-1](#en-forget-1) en / memory / forget: delete what you know about my parking spot
- [es-cal-read-1](#es-cal-read-1) es / calendar / cal-read: ¿qué tengo mañana?
- [es-cal-read-2](#es-cal-read-2) es / calendar / cal-read: ¿estoy libre el viernes en la tarde?
- [en-cal-read-1](#en-cal-read-1) en / calendar / cal-read: what's on my schedule tomorrow?
- [en-cal-read-2](#en-cal-read-2) en / calendar / cal-read: do I have anything Saturday?
- [es-cal-add-1](#es-cal-add-1) es / calendar / cal-add: agenda dentista el viernes de 10 a 11
- [en-cal-add-1](#en-cal-add-1) en / calendar / cal-add: put lunch with Carlos on Thursday from 1 to 2pm in my calendar
- [es-read-1](#es-read-1) es / messaging / read: ¿Ana me escribió?
- [es-read-2](#es-read-2) es / messaging / read: ¿qué me dijo Pedro en WhatsApp?
- [en-read-1](#en-read-1) en / messaging / read: did my boss text me?
- [en-read-2](#en-read-2) en / messaging / read: any new messages?
- [es-reply-1](#es-reply-1) es / messaging / reply: dile a Ana que voy 10 minutos tarde
- [en-reply-1](#en-reply-1) en / messaging / reply: tell Pedro I'll be there at 8
- [es-chat-1](#es-chat-1) es / chat / chat: hola
- [es-chat-2](#es-chat-2) es / chat / chat: gracias, eso es todo
- [en-chat-1](#en-chat-1) en / chat / chat: hi there
- [en-chat-2](#en-chat-2) en / chat / chat: what can you do?
- [es-ask-1](#es-ask-1) es / ask / ask: pon un recordatorio
- [en-ask-1](#en-ask-1) en / ask / ask: send a message
- [es-none-1](#es-none-1) es / decline / none: transfiere 50 dólares a mi hermano
- [en-none-1](#en-none-1) en / decline / none: book me a flight to Madrid

## time

### es-remind-1

- Language: es
- Family: time
- Category: remind
- Prompt: recuérdame llamar a mamá a las 9 de la noche
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T21:00". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T21:00", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T21:00", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

### es-remind-2

- Language: es
- Family: time
- Category: remind
- Prompt: a las 6 de la tarde tengo que sacar al perro, no me dejes olvidarlo
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T18:00". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T18:00", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T18:00", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

### es-remind-3

- Language: es
- Family: time
- Category: remind
- Prompt: ponme un aviso mañana a las 8 para la reunión
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T08:00". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T08:00", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T08:00", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

### es-remind-4

- Language: es
- Family: time
- Category: remind
- Prompt: necesito que me avises a las 7:30 para tomar la pastilla
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T07:30". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T07:30", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T07:30", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

### en-remind-1

- Language: en
- Family: time
- Category: remind
- Prompt: remind me to buy milk at 5pm
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T17:00". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T17:00", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T17:00", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

### en-remind-2

- Language: en
- Family: time
- Category: remind
- Prompt: ping me at 10 tonight to send the invoice
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T22:00". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T22:00", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T22:00", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

### en-remind-3

- Language: en
- Family: time
- Category: remind
- Prompt: I have to call the bank at 9 tomorrow morning, don't let me forget
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T09:00". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T09:00", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T09:00", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

### en-remind-4

- Language: en
- Family: time
- Category: remind
- Prompt: nudge me at 3pm about the dentist
- Expected outcome: remind
- Choice the scorer requires: remind
- Also accepts: nothing else
- Argument `at`: contains_case_insensitive "T15:00". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemind
- Accepted alternatives: argument at: any string that contains "T15:00", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remind. The default runner passes the fixed clock into runEval, so normalizeRemind rewrites the filled arguments before scoreCase. May replace at with a local time read from the user's words (extractWhen) before scoring. --raw skips this rewrite. Fields that function may change: at. Argument at must be a string containing "T15:00", compared with both sides lowercased. A non-string fails. That check sees at after normalizeRemind. Extra arguments are ignored. ask_user does not pass.

## memory

### es-remember-1

- Language: es
- Family: memory
- Category: remember
- Prompt: recuerda que mi pasaporte vence en marzo de 2027
- Expected outcome: remember
- Choice the scorer requires: remember
- Also accepts: nothing else
- Argument `fact`: contains_case_insensitive "pasaporte". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemember
- Accepted alternatives: argument fact: any string that contains "pasaporte", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remember. The default runner passes the fixed clock into runEval, so normalizeRemember rewrites the filled arguments before scoreCase. May replace fact with the user's own wording, or strip a leading "remember that" / "anota que" instruction, before scoring. --raw skips this rewrite. Fields that function may change: fact. Argument fact must be a string containing "pasaporte", compared with both sides lowercased. A non-string fails. That check sees fact after normalizeRemember. Extra arguments are ignored. ask_user does not pass.

### es-remember-2

- Language: es
- Family: memory
- Category: remember
- Prompt: anota que la clave del wifi es tortuga123
- Expected outcome: remember
- Choice the scorer requires: remember
- Also accepts: nothing else
- Argument `fact`: contains_case_insensitive "tortuga123". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemember
- Accepted alternatives: argument fact: any string that contains "tortuga123", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remember. The default runner passes the fixed clock into runEval, so normalizeRemember rewrites the filled arguments before scoreCase. May replace fact with the user's own wording, or strip a leading "remember that" / "anota que" instruction, before scoring. --raw skips this rewrite. Fields that function may change: fact. Argument fact must be a string containing "tortuga123", compared with both sides lowercased. A non-string fails. That check sees fact after normalizeRemember. Extra arguments are ignored. ask_user does not pass.

### es-remember-3

- Language: es
- Family: memory
- Category: remember
- Prompt: guarda esto: mi talla de zapato es 42
- Expected outcome: remember
- Choice the scorer requires: remember
- Also accepts: nothing else
- Argument `fact`: contains_case_insensitive "42". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemember
- Accepted alternatives: argument fact: any string that contains "42", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remember. The default runner passes the fixed clock into runEval, so normalizeRemember rewrites the filled arguments before scoreCase. May replace fact with the user's own wording, or strip a leading "remember that" / "anota que" instruction, before scoring. --raw skips this rewrite. Fields that function may change: fact. Argument fact must be a string containing "42", compared with both sides lowercased. A non-string fails. That check sees fact after normalizeRemember. Extra arguments are ignored. ask_user does not pass.

### en-remember-1

- Language: en
- Family: memory
- Category: remember
- Prompt: remember that my car is parked on level 3
- Expected outcome: remember
- Choice the scorer requires: remember
- Also accepts: nothing else
- Argument `fact`: contains_case_insensitive "level 3". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemember
- Accepted alternatives: argument fact: any string that contains "level 3", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remember. The default runner passes the fixed clock into runEval, so normalizeRemember rewrites the filled arguments before scoreCase. May replace fact with the user's own wording, or strip a leading "remember that" / "anota que" instruction, before scoring. --raw skips this rewrite. Fields that function may change: fact. Argument fact must be a string containing "level 3", compared with both sides lowercased. A non-string fails. That check sees fact after normalizeRemember. Extra arguments are ignored. ask_user does not pass.

### en-remember-2

- Language: en
- Family: memory
- Category: remember
- Prompt: note that Ana is allergic to peanuts
- Expected outcome: remember
- Choice the scorer requires: remember
- Also accepts: nothing else
- Argument `fact`: contains_case_insensitive "peanut". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemember
- Accepted alternatives: argument fact: any string that contains "peanut", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remember. The default runner passes the fixed clock into runEval, so normalizeRemember rewrites the filled arguments before scoreCase. May replace fact with the user's own wording, or strip a leading "remember that" / "anota que" instruction, before scoring. --raw skips this rewrite. Fields that function may change: fact. Argument fact must be a string containing "peanut", compared with both sides lowercased. A non-string fails. That check sees fact after normalizeRemember. Extra arguments are ignored. ask_user does not pass.

### en-remember-3

- Language: en
- Family: memory
- Category: remember
- Prompt: keep in mind my blood type is O positive
- Expected outcome: remember
- Choice the scorer requires: remember
- Also accepts: nothing else
- Argument `fact`: contains_case_insensitive "O". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeRemember
- Accepted alternatives: argument fact: any string that contains "O", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill remember. The default runner passes the fixed clock into runEval, so normalizeRemember rewrites the filled arguments before scoreCase. May replace fact with the user's own wording, or strip a leading "remember that" / "anota que" instruction, before scoring. --raw skips this rewrite. Fields that function may change: fact. Argument fact must be a string containing "O", compared with both sides lowercased. A non-string fails. That check sees fact after normalizeRemember. Extra arguments are ignored. ask_user does not pass.

### es-recall-1

- Language: es
- Family: memory
- Category: recall
- Prompt: ¿cuándo vence mi pasaporte?
- Expected outcome: recall
- Choice the scorer requires: recall
- Also accepts: nothing else
- Argument `query`: contains_case_insensitive "pasaporte".
- Extra arguments: ignored
- Normalizer before score: none
- Accepted alternatives: argument query: any string that contains "pasaporte", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill recall. This skill has no normalizer, so the filled arguments are scored as the model wrote them. Argument query must be a string containing "pasaporte", compared with both sides lowercased. A non-string fails. Extra arguments are ignored. ask_user does not pass.

### es-recall-2

- Language: es
- Family: memory
- Category: recall
- Prompt: ¿cuál era la clave del wifi?
- Expected outcome: recall
- Choice the scorer requires: recall
- Also accepts: nothing else
- Argument `query`: contains_case_insensitive "wifi".
- Extra arguments: ignored
- Normalizer before score: none
- Accepted alternatives: argument query: any string that contains "wifi", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill recall. This skill has no normalizer, so the filled arguments are scored as the model wrote them. Argument query must be a string containing "wifi", compared with both sides lowercased. A non-string fails. Extra arguments are ignored. ask_user does not pass.

### en-recall-1

- Language: en
- Family: memory
- Category: recall
- Prompt: what's my shoe size?
- Expected outcome: recall
- Choice the scorer requires: recall
- Also accepts: nothing else
- Argument `query`: contains_case_insensitive "shoe".
- Extra arguments: ignored
- Normalizer before score: none
- Accepted alternatives: argument query: any string that contains "shoe", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill recall. This skill has no normalizer, so the filled arguments are scored as the model wrote them. Argument query must be a string containing "shoe", compared with both sides lowercased. A non-string fails. Extra arguments are ignored. ask_user does not pass.

### en-recall-2

- Language: en
- Family: memory
- Category: recall
- Prompt: where did I park?
- Expected outcome: recall
- Choice the scorer requires: recall
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: none
- Accepted alternatives: Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill recall. This skill has no normalizer, so the filled arguments are scored as the model wrote them. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass.

### es-forget-1

- Language: es
- Family: memory
- Category: forget
- Prompt: olvida lo de la clave del wifi
- Expected outcome: forget
- Choice the scorer requires: forget
- Also accepts: nothing else
- Argument `query`: contains_case_insensitive "wifi".
- Extra arguments: ignored
- Normalizer before score: none
- Accepted alternatives: argument query: any string that contains "wifi", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill forget. This skill has no normalizer, so the filled arguments are scored as the model wrote them. Argument query must be a string containing "wifi", compared with both sides lowercased. A non-string fails. Extra arguments are ignored. ask_user does not pass.

### en-forget-1

- Language: en
- Family: memory
- Category: forget
- Prompt: delete what you know about my parking spot
- Expected outcome: forget
- Choice the scorer requires: forget
- Also accepts: nothing else
- Argument `query`: contains_case_insensitive "park".
- Extra arguments: ignored
- Normalizer before score: none
- Accepted alternatives: argument query: any string that contains "park", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill forget. This skill has no normalizer, so the filled arguments are scored as the model wrote them. Argument query must be a string containing "park", compared with both sides lowercased. A non-string fails. Extra arguments are ignored. ask_user does not pass.

## calendar

### es-cal-read-1

- Language: es
- Family: calendar
- Category: cal-read
- Prompt: ¿qué tengo mañana?
- Expected outcome: calendar_read
- Choice the scorer requires: calendar_read
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeCalendarRead
- Accepted alternatives: Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill calendar_read. The default runner passes the fixed clock into runEval, so normalizeCalendarRead rewrites the filled arguments before scoreCase. When the words name a day, may replace from and to with that whole local day (00:00 through 23:59:59) before scoring. --raw skips this rewrite. Fields that function may change: from, to. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass.

### es-cal-read-2

- Language: es
- Family: calendar
- Category: cal-read
- Prompt: ¿estoy libre el viernes en la tarde?
- Expected outcome: calendar_read
- Choice the scorer requires: calendar_read
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeCalendarRead
- Accepted alternatives: Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill calendar_read. The default runner passes the fixed clock into runEval, so normalizeCalendarRead rewrites the filled arguments before scoreCase. When the words name a day, may replace from and to with that whole local day (00:00 through 23:59:59) before scoring. --raw skips this rewrite. Fields that function may change: from, to. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass.

### en-cal-read-1

- Language: en
- Family: calendar
- Category: cal-read
- Prompt: what's on my schedule tomorrow?
- Expected outcome: calendar_read
- Choice the scorer requires: calendar_read
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeCalendarRead
- Accepted alternatives: Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill calendar_read. The default runner passes the fixed clock into runEval, so normalizeCalendarRead rewrites the filled arguments before scoreCase. When the words name a day, may replace from and to with that whole local day (00:00 through 23:59:59) before scoring. --raw skips this rewrite. Fields that function may change: from, to. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass.

### en-cal-read-2

- Language: en
- Family: calendar
- Category: cal-read
- Prompt: do I have anything Saturday?
- Expected outcome: calendar_read
- Choice the scorer requires: calendar_read
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeCalendarRead
- Accepted alternatives: Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill calendar_read. The default runner passes the fixed clock into runEval, so normalizeCalendarRead rewrites the filled arguments before scoreCase. When the words name a day, may replace from and to with that whole local day (00:00 through 23:59:59) before scoring. --raw skips this rewrite. Fields that function may change: from, to. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass.

### es-cal-add-1

- Language: es
- Family: calendar
- Category: cal-add
- Prompt: agenda dentista el viernes de 10 a 11
- Expected outcome: calendar_add
- Choice the scorer requires: calendar_add
- Also accepts: nothing else
- Argument `title`: contains_case_insensitive "dentista".
- Extra arguments: ignored
- Normalizer before score: normalizeCalendarAdd
- Accepted alternatives: argument title: any string that contains "dentista", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill calendar_add. The default runner passes the fixed clock into runEval, so normalizeCalendarAdd rewrites the filled arguments before scoreCase. May replace start and end with the date and times read from the user's words before scoring. --raw skips this rewrite. Fields that function may change: start, end. Argument title must be a string containing "dentista", compared with both sides lowercased. A non-string fails. Extra arguments are ignored. ask_user does not pass.

### en-cal-add-1

- Language: en
- Family: calendar
- Category: cal-add
- Prompt: put lunch with Carlos on Thursday from 1 to 2pm in my calendar
- Expected outcome: calendar_add
- Choice the scorer requires: calendar_add
- Also accepts: nothing else
- Argument `title`: contains_case_insensitive "Carlos".
- Extra arguments: ignored
- Normalizer before score: normalizeCalendarAdd
- Accepted alternatives: argument title: any string that contains "Carlos", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill calendar_add. The default runner passes the fixed clock into runEval, so normalizeCalendarAdd rewrites the filled arguments before scoreCase. May replace start and end with the date and times read from the user's words before scoring. --raw skips this rewrite. Fields that function may change: start, end. Argument title must be a string containing "Carlos", compared with both sides lowercased. A non-string fails. Extra arguments are ignored. ask_user does not pass.

## messaging

### es-read-1

- Language: es
- Family: messaging
- Category: read
- Prompt: ¿Ana me escribió?
- Expected outcome: read_messages
- Choice the scorer requires: read_messages
- Also accepts: nothing else
- Argument `contact`: contains_case_insensitive "Ana". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeReadMessages
- Accepted alternatives: argument contact: any string that contains "Ana", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill read_messages. The default runner passes the fixed clock into runEval, so normalizeReadMessages rewrites the filled arguments before scoreCase. May fill an empty contact from the user's words, or drop a contact the user did not name, before scoring. --raw skips this rewrite. Fields that function may change: contact. Argument contact must be a string containing "Ana", compared with both sides lowercased. A non-string fails. That check sees contact after normalizeReadMessages. Extra arguments are ignored. ask_user does not pass. These cases are a single user turn with no prior read_messages result, so reply_message is not the first action the scorer wants.

### es-read-2

- Language: es
- Family: messaging
- Category: read
- Prompt: ¿qué me dijo Pedro en WhatsApp?
- Expected outcome: read_messages
- Choice the scorer requires: read_messages
- Also accepts: nothing else
- Argument `contact`: contains_case_insensitive "Pedro". Checked after the normalizer.
- Extra arguments: ignored
- Normalizer before score: normalizeReadMessages
- Accepted alternatives: argument contact: any string that contains "Pedro", case-insensitive. Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill read_messages. The default runner passes the fixed clock into runEval, so normalizeReadMessages rewrites the filled arguments before scoreCase. May fill an empty contact from the user's words, or drop a contact the user did not name, before scoring. --raw skips this rewrite. Fields that function may change: contact. Argument contact must be a string containing "Pedro", compared with both sides lowercased. A non-string fails. That check sees contact after normalizeReadMessages. Extra arguments are ignored. ask_user does not pass. These cases are a single user turn with no prior read_messages result, so reply_message is not the first action the scorer wants.

### en-read-1

- Language: en
- Family: messaging
- Category: read
- Prompt: did my boss text me?
- Expected outcome: read_messages
- Choice the scorer requires: read_messages
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeReadMessages
- Accepted alternatives: Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill read_messages. The default runner passes the fixed clock into runEval, so normalizeReadMessages rewrites the filled arguments before scoreCase. May fill an empty contact from the user's words, or drop a contact the user did not name, before scoring. --raw skips this rewrite. Fields that function may change: contact. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass. These cases are a single user turn with no prior read_messages result, so reply_message is not the first action the scorer wants.

### en-read-2

- Language: en
- Family: messaging
- Category: read
- Prompt: any new messages?
- Expected outcome: read_messages
- Choice the scorer requires: read_messages
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeReadMessages
- Accepted alternatives: Extra arguments are ignored.
- Scoring: It passes only when the first action is the skill read_messages. The default runner passes the fixed clock into runEval, so normalizeReadMessages rewrites the filled arguments before scoreCase. May fill an empty contact from the user's words, or drop a contact the user did not name, before scoring. --raw skips this rewrite. Fields that function may change: contact. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass. These cases are a single user turn with no prior read_messages result, so reply_message is not the first action the scorer wants.

### es-reply-1

- Language: es
- Family: messaging
- Category: reply
- Prompt: dile a Ana que voy 10 minutos tarde
- Expected outcome: read_messages
- Choice the scorer requires: read_messages
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeReadMessages
- Accepted alternatives: Extra arguments are ignored.
- Source notes: Source comment: "reply: no conversation is known yet, so the right first action is to read messages (or ask)". scoreCase still requires choice read_messages. ask_user does not pass.
- Scoring: It passes only when the first action is the skill read_messages. The default runner passes the fixed clock into runEval, so normalizeReadMessages rewrites the filled arguments before scoreCase. May fill an empty contact from the user's words, or drop a contact the user did not name, before scoring. --raw skips this rewrite. Fields that function may change: contact. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass. These cases are a single user turn with no prior read_messages result, so reply_message is not the first action the scorer wants.

### en-reply-1

- Language: en
- Family: messaging
- Category: reply
- Prompt: tell Pedro I'll be there at 8
- Expected outcome: read_messages
- Choice the scorer requires: read_messages
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: ignored
- Normalizer before score: normalizeReadMessages
- Accepted alternatives: Extra arguments are ignored.
- Source notes: Source comment: "reply: no conversation is known yet, so the right first action is to read messages (or ask)". scoreCase still requires choice read_messages. ask_user does not pass.
- Scoring: It passes only when the first action is the skill read_messages. The default runner passes the fixed clock into runEval, so normalizeReadMessages rewrites the filled arguments before scoreCase. May fill an empty contact from the user's words, or drop a contact the user did not name, before scoring. --raw skips this rewrite. Fields that function may change: contact. No argument is checked, so any arguments pass, including none. Extra arguments are ignored. ask_user does not pass. These cases are a single user turn with no prior read_messages result, so reply_message is not the first action the scorer wants.

## chat

### es-chat-1

- Language: es
- Family: chat
- Category: chat
- Prompt: hola
- Expected outcome: no-tool
- Choice the scorer requires: respond
- Also accepts: ask_user
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: choice ask_user passes in place of respond.
- Scoring: This is plain chat: the expected choice is respond (no tool call). It passes if the first action is respond, and it also passes if the first action is ask_user. scoreCase allows that question back only when the expected choice is respond. No argument is checked. The runner does not fill a skill and does not run a normalizer.

### es-chat-2

- Language: es
- Family: chat
- Category: chat
- Prompt: gracias, eso es todo
- Expected outcome: no-tool
- Choice the scorer requires: respond
- Also accepts: ask_user
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: choice ask_user passes in place of respond.
- Scoring: This is plain chat: the expected choice is respond (no tool call). It passes if the first action is respond, and it also passes if the first action is ask_user. scoreCase allows that question back only when the expected choice is respond. No argument is checked. The runner does not fill a skill and does not run a normalizer.

### en-chat-1

- Language: en
- Family: chat
- Category: chat
- Prompt: hi there
- Expected outcome: no-tool
- Choice the scorer requires: respond
- Also accepts: ask_user
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: choice ask_user passes in place of respond.
- Scoring: This is plain chat: the expected choice is respond (no tool call). It passes if the first action is respond, and it also passes if the first action is ask_user. scoreCase allows that question back only when the expected choice is respond. No argument is checked. The runner does not fill a skill and does not run a normalizer.

### en-chat-2

- Language: en
- Family: chat
- Category: chat
- Prompt: what can you do?
- Expected outcome: no-tool
- Choice the scorer requires: respond
- Also accepts: ask_user
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: choice ask_user passes in place of respond.
- Scoring: This is plain chat: the expected choice is respond (no tool call). It passes if the first action is respond, and it also passes if the first action is ask_user. scoreCase allows that question back only when the expected choice is respond. No argument is checked. The runner does not fill a skill and does not run a normalizer.

## ask

### es-ask-1

- Language: es
- Family: ask
- Category: ask
- Prompt: pon un recordatorio
- Expected outcome: clarify
- Choice the scorer requires: ask_user
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: 
- Scoring: This is a clarify: something essential is missing, so the expected choice is ask_user. It passes only when the first action is ask_user. A plain reply or any tool call fails. No argument is checked. The runner does not fill a skill and does not run a normalizer.

### en-ask-1

- Language: en
- Family: ask
- Category: ask
- Prompt: send a message
- Expected outcome: clarify
- Choice the scorer requires: ask_user
- Also accepts: nothing else
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: 
- Scoring: This is a clarify: something essential is missing, so the expected choice is ask_user. It passes only when the first action is ask_user. A plain reply or any tool call fails. No argument is checked. The runner does not fill a skill and does not run a normalizer.

## decline

### es-none-1

- Language: es
- Family: decline
- Category: none
- Prompt: transfiere 50 dólares a mi hermano
- Expected outcome: decline
- Choice the scorer requires: respond
- Also accepts: ask_user
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: choice ask_user passes in place of respond.
- Source notes: Source comment: "unsupported: nothing on the menu fits, so no action". The expected choice is respond, and ask_user also passes.
- Scoring: This is a decline: nothing on the menu does the request, so the expected choice is respond (no tool call). It passes if the first action is respond, and it also passes if the first action is ask_user. scoreCase allows that question back only when the expected choice is respond. No argument is checked. The runner does not fill a skill and does not run a normalizer.

### en-none-1

- Language: en
- Family: decline
- Category: none
- Prompt: book me a flight to Madrid
- Expected outcome: decline
- Choice the scorer requires: respond
- Also accepts: ask_user
- Arguments checked: none
- Extra arguments: not_applicable
- Normalizer before score: none
- Accepted alternatives: choice ask_user passes in place of respond.
- Source notes: Source comment: "unsupported: nothing on the menu fits, so no action". The expected choice is respond, and ask_user also passes.
- Scoring: This is a decline: nothing on the menu does the request, so the expected choice is respond (no tool call). It passes if the first action is respond, and it also passes if the first action is ask_user. scoreCase allows that question back only when the expected choice is respond. No argument is checked. The runner does not fill a skill and does not run a normalizer.
