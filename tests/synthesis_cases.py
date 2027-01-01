"""Texts for test_synthesis_verifier.py: (text, the records it was written from). Every record is made up.

Most of them were written by hand. The local model of the nightly job (gemma4:e4b-it-q8_0) wrote the texts in
FROM_MODEL, and the records KETTLE and SENSOR. These were read by hand: they are faithful.

They are here to notice a broken rule. They do not show how often the check is right: the rules were written with
most of them at hand.
"""

RELAY = "Never bind the relay to 0.0.0.0; it must listen on 127.0.0.1:9313 only, because the valve API has no login."
COPY = "greenhouse-copy takes about 35 minutes for 214 GB and keeps 14 daily and 8 weekly copies on /mnt/shed/backup."
MOUNT = (
    "Do not start greenhouse-copy unless /mnt/shed is mounted: it exits with code 4 and does NOT fall back to the "
    "system disk."
)
PUMP = "Never restart the pump without closing valve 3."
DRY = "The pump must not run dry for more than 30 seconds."
CERT = "The certificate for gate.farm.internal expires on 2026-09-30 and is NOT renewed automatically."
LOGIN = "Password logins over SSH are disabled on barn since commit 4f9c2e7ab1; use the key in ~/.ssh/barn_ed25519."
PODMAN = "On the Linux nodes use podman, not docker."
TELE = "Telemetry is off by default. Set FARM_TELEMETRY=1 to turn it on."
PORTS = "The relay listens on port 9313 and the collector on port 9314."
HEAT = "Heating must stay off above 24.5 C."
ALARM = "The flow alarm fires below 1.2 l/min and not above that."
QUOTA = "The weather service allows 1,000 requests per day; the client counts them in /var/lib/irrigation/quota.json."
TESTS = "The suite has 811 tests; 3 are skipped when the network is off. Run it with `pytest -q -p no:cacheprovider`."
SCRIPTS = "Scripts that still use --legacy fail with exit code 2 since version 3.8.1."
SCHED = "The watering run starts at 02:15 on mill and logs to /var/log/irrigation/run.log."
RELOAD = "irrigationd reads zones.toml only at start; `systemctl reload irrigationd` is not enough after an edit."
KEYS = "API keys live in the login keychain on loft and are never written to .env files."
SPARE = "Marit has the only spare antenna. It stands in the shed behind the feed barrels."
DB = "The dashboard listens on port 3000 and the database on port 5432. Both run on granary."
SWITCH = "The switch on port 5 blocks SMB from the camera network."
RETRY = (
    "The uploader retries 3 times with pauses of 2, 4 and 8 seconds, then it writes the file to "
    "/var/spool/upload/failed."
)
KERNEL = (
    "The rack draws 640 W idle and 1180 W under load, so training jobs must stop before the UPS runs out after 11 "
    "minutes."
)
DELETE = "Raw frames are deleted after 90 days; the daily summaries are kept forever."
MODEL_SERVER = (
    "The model server on loft keeps one 9B model in memory (about 13 GB). Loading a second one evicts the first."
)
PYTHON = "The importer needs Python 3.11 or newer; older versions lack the tomllib module."
QUEUE = "The queue holds at most 500 jobs. Further jobs are refused with error E_QUEUE_FULL."
OLD = "Backups older than 90 days are deleted every Sunday at 04:00."
TOKEN = "Access to https://hub.farm.internal:8443/api is denied without a token."
LINK = "The backup link uses 2001:db8:42::2 and 203.0.113.0/24; ports 9000-9004 stay reserved for it."
SYNC = "The sync is one-way: loft never writes to barn."
LAMPS = "Two of the four lamps in the shed are broken; the spare part costs 12.50 EUR."
FUNC = "load_zones() caches the file for 5 minutes; call reset_cache() after an edit."
SHARE = "On 2026-11-03 disk usage on loft was 87% (3.1 TB of 3.6 TB)."
LOGS = "No log line is lost when the disk is full, because the writer waits."
WAIT = "Wait for the export to finish before you start the copy; otherwise the table is locked."
STATE = "The valve state is open in summer and closed in winter."
AGENT = "Agent sessions may not push to main. Only Marit approves a release."
RATIO = "The new index cut the query time from 420 ms to 35 ms on the loft data set."
STOPPED = "The watering run was stopped on 2026-05-20 because of the frost."
SAYS = 'The alarm panel says "valve closed, pump idle" at night.'
SKIP = "The network tests are skipped on barn. Never skip the checksum step."
BANNED = "Binding the relay to 0.0.0.0 is forbidden."
ROOT = "The relay runs as a non-root user."
RESERVED = "Ports 9000 to 9004 stay reserved. The relay is on barn, port 9313."
LEAST = "The importer needs Python >=3.11. Keep the queue at <=500 jobs and keep no fewer than 14 daily copies."
FROST = "If the shed disk is not mounted at /mnt/shed, the frost alarm fires."
RELEASE = "Release 3.8 dropped --legacy. barn runs kernel 6.18.1. The tools need Python 3.10."
RUN = [
    ("The watering run starts at 02:15.", "2026-03-01"),
    ("The watering run was moved to 03:40 because of the new pump.", "2026-05-20"),
]
OLD_LOGS = "Keep no more than 5 old logs and no fewer than 14 daily copies."
BIND = "Never bind the relay to 0.0.0.0. Bind the collector to 127.0.0.1."
PROBE_IDS = "Probe ids are three digits with leading zeros: 007, not 7."
COPY_LOCK = (
    "Do not start greenhouse-copy by hand while climate-export runs: both lock the table and the export then fails."
)
SECOND_FEED = "The label printer on barn answers only after the SECOND paper feed. That is normal, not a jam."
PORT_LIST = "Ports: collector 9313, relay 9314, dashboard 3000. Nothing listens on 8080 any more."
SIX = "The sensors reach the collector only over IPv6: 2001:db8:789a::10, port 9313."
BOTH_COPIES = "greenhouse-copy keeps 14 daily and 8 weekly copies on /mnt/shed/backup and takes about 35 minutes."
PHONE = [
    ("The duty phone is with Jonas in the first half of the month.", 1),
    ("The duty phone is with Marit for the whole month, Jonas is on leave.", 2),
]
CONFIG = (
    'Pass "strict=False" to `load_zones(path, strict=False)` for old files. The "human-friendly" output is for '
    "the panel."
)
RETURNS = "read_probe() returns None when the probe is asleep. If the reading is not None, it is stored."
INTERNAL = "This module has no documented API and should not be used directly."
BLANKS = "Blank lines in zones.toml are skipped."
START = "The zone table must be set before the first run. The queue should not be relied on after a crash."
VALVES = "Close valve 3, then restart the pump."
BLOCKED = "The order in which blocked jobs are started should not be relied on."
KEY = "A key file is required on gatehouse. The restore must finish before 05:00. The door code is 0815."
ASKED = [
    "Are password logins enabled on barn? Does it keep 8 daily copies?",
    "sshd on barn: PasswordAuthentication no.",
]
ANSWERED = [
    "Are password logins enabled on barn? Does it keep 8 daily copies?",
    "Password logins are disabled on barn. It keeps 14 daily and 8 weekly copies.",
]
ISBN = (
    "The ISBN importer silently skipped records without a publisher (1,312 of 48,900). Since commit 77b1e0d they are "
    "imported and listed in import_warnings.csv."
)
REMINDERS = (
    "Reminders go out at 07:30 on workdays. Nobody gets more than one mail a day, even with several overdue books."
)
SNAPSHOTS = (
    "Snapshots may be updated with `make snapshots`, but only after somebody has looked at the diff. CI never "
    "updates them."
)
ICECAST = (
    "Do not restart icecast during a broadcast. `systemctl reload icecast` is enough for a new mount point and keeps "
    "the listeners connected."
)
SYNONYMS = (
    "Synonyms are read from config/synonyms.txt when the index is created, not at query time. An edit has no effect "
    "until the next reindex."
)
GATES = [
    ("The coverage gate is 80%.", "2026-04-17"),
    ("The coverage gate was raised to 85% and now also counts branches.", "2026-10-01"),
]
JOBS = "The copy job runs on barn. It keeps 14 files. The log job keeps 5 files."
LOCK = "A lock that does not answer within 8 s is marked as offline; the booking is kept and support gets a ticket."
SCANNER = (
    "The scanner accepts a ticket once. A second scan within 60 seconds is treated as the same entry, a later one is "
    "refused."
)
BEACH = (
    "The harbour camera must not record the beach. The mask in camera.json hides it; check it after every firmware "
    "update."
)
WEBHOOKS = (
    "Webhooks of the payment provider arrive more than once. The handler has to be idempotent: it stores the event "
    "id and ignores known ones."
)
EBIKES = "In winter mode (1 December to 28 February) e-bikes with less than 30% battery cannot be rented."
MIRROR = (
    "The mirror in Oslo is down since May. Jobs without a priority get 50. Files that nobody has opened for a year "
    "are deleted."
)
CLEANING = [
    ("A cleaning cycle takes 45 minutes at 80 \u00b0C.", "2026-02-09"),
    ("The cleaning cycle was shortened to 30 minutes at 85 \u00b0C.", "2026-09-03"),
]
OLD_PUMP = "The pump in the old greenhouse must not run dry for more than\n30 seconds, because the seal melts."
SECOND_KEY = "The certificate on the gatehouse must never be renewed without\nMarit, who holds the second key."
BY_HAND = "Unless the disk in the shed was mounted by hand beforehand,\nMarit must not start the copy."
BY_AUTUMN = (
    "Renew the certificate of gate.farm.internal by hand before 30\nSeptember 2026. The model on loft needs a card "
    "with at least 13\nGB of memory."
)
LINES = "The relay is not reachable at night\n`loft` is reachable"
CHALK = "Loose chalk is forbidden because it clogs the air filters. Liquid chalk is fine."
OSLO = [
    ("The mirror in Oslo is 15 minutes behind the main registry.", "2026-02-02"),
    ("The delay of the mirror in Oslo went down to 2 minutes with the new sync job.", "2026-08-12"),
]
DOOR = [
    ("The door code changes on the first day of each month.", "2026-01-08"),
    ("There are no door codes any more; members open the door with their card.", "2026-07-01"),
]
SHEETS = [
    ("The rollers are checked after every 2,000 sheets.", "2026-02-10"),
    ("The rollers are checked after every 1,500 sheets.", "2026-09-15"),
]
CHOIR = [
    ("The choir rehearses in the gym on Wednesdays at 19:30.", "2026-02-10"),
    ("The choir moved to the church hall, same day and time.", "2026-09-15"),
]
CONDUCTOR = [
    ("Tilda conducts the choir.", "2026-02-10"),
    ("Since September Rasmus conducts the choir; Tilda sings in the alto section.", "2026-09-15"),
]
LAMP = [("The flat field lamp is broken.", "2026-02-10"), ("The flat field lamp works again.", "2026-09-15")]
CHANNEL = [
    ("Drivers use radio channel 3.", "2026-02-10"),
    ("There is no radio channel for the drivers any more; they call the control desk on 5521.", "2026-09-15"),
]
POWDER = [
    ("The dishwasher needs 12 g of powder per run.", "2026-02-10"),
    ("Correction: the dishwasher needs 21 g of powder per run, not 12 g.", "2026-09-15"),
]
TICKET = [
    ("A night ticket costs 4.50 EUR.", "2026-02-10"),
    ("A night ticket costs 5.20 EUR since 1 August 2026.", "2026-09-15"),
]
PAPER_SIZE = "The press takes paper up to A2, but not thicker than 300 g/m2. The wire must be no thinner than 2 mm."
ROOM = "The sensor room must stay below 10 \u00b0C."
NIGHT_JOB = [("The night job was switched off.", "2026-02-10"), ("The night job is switched on again.", "2026-09-15")]
BACKUPS = [
    ("Backups go to hayloft.", "2026-01-01"),
    ("Backups go to silo since the disk in hayloft died.", "2026-02-01"),
]
KERNELS = [("barn runs kernel 6.17.4.", "2026-01-01"), ("barn runs kernel 6.18.1 after the update.", "2026-02-01")]
LIMITS = [
    ("The limit is 2,500 requests per day.", "2026-05-01"),
    ("Since August 1, 2026 the limit is 1,000 requests per day.", "2026-08-02"),
]
STARTED_BY = [
    ("Jobs on loft are started by cron.", None),
    ("Jobs on loft are started by launchd now; cron is no longer used.", None),
]
ANTENNA = [("Marit has the spare antenna.", 1), ("Jonas has the spare antenna now.", 2)]
STORE = [("The state is kept in Postgres.", 1), ("The state was migrated to SQLite.", 2)]
STORE_2 = [("The state is kept in Postgres.", 1), ("SQLite replaced Postgres on 2026-06-01.", 2)]
SWITCHED_ON = [("Telemetry is off.", 1), ("Telemetry is on since the audit.", 2)]
SERVICE = [
    ("The service listens on port 8080.", "2026-01-01T00:00:00Z"),
    ("The service moved to port 9090.", "2026-06-01T00:00:00Z"),
]
HOLDS = [("Postgres holds the state.", 1), ("SQLite replaced Postgres.", 2)]
KETTLE = [
    ("The main kettle temperature limit is set to 95\u00b0C, which should be checked in `/config/kettle/settings.json`.",
     1),
    ("The maximum temperature for the main kettle has been raised to 98\u00b0C; check `/config/kettle/settings.json` for "
     "the updated limit.",
     2),
]  # fmt: skip
SENSOR = [
    ("The temperature sensor in Gallery C reported an offline status on 2024-05-10; it needs replacing.", 1),
    ("The temperature sensor in Gallery C was replaced, and the new unit is reporting nominal status.", 2),
]
STUDIO_LINK = [
    ("If the studio link fails, the transmitter plays a loop from its SD card.", "2026-03-04"),
    ("If the studio link fails, the transmitter takes the web stream; the SD card is no longer used.", "2026-10-21"),
]

FAITHFUL: list[tuple] = [  # says what the records say, in other words
    ("The relay must only listen on 127.0.0.1:9313, never on 0.0.0.0, since the valve API has no login.", [RELAY]),
    ("Binding the relay to 0.0.0.0 is forbidden because the valve API lacks a login.", [RELAY]),
    ("Keep the relay on 127.0.0.1 (port 9313): the valve API has no login.", [RELAY]),
    ("**Relay**: bind to `127.0.0.1:9313` only.", [RELAY]),
    ("greenhouse-copy needs roughly 35 min for 214 GB; 14 daily and 8 weekly copies are kept in `/mnt/shed/backup`.",
     [COPY]),
    ("The greenhouse copy holds 14 daily plus 8 weekly copies under /mnt/shed/backup/.", [COPY]),
    ("A run of greenhouse-copy moves 214 GB in about 35 minutes.", [COPY]),
    ("Start greenhouse-copy only if /mnt/shed is mounted; otherwise it exits with code 4.", [MOUNT]),
    ("If /mnt/shed is unmounted, greenhouse-copy exits with code 4 and skips system disk fallback.", [MOUNT]),
    ("greenhouse-copy may start only after /mnt/shed has been mounted.", [MOUNT]),
    ("greenhouse-copy requires a mounted /mnt/shed and never falls back to the system disk (exit code 4).", [MOUNT]),
    ("Close valve 3 before you restart the pump.", [PUMP]),
    ("Restart the pump only after closing valve 3.", [PUMP]),
    ("The pump must never be restarted while valve 3 is open.", [PUMP]),
    ("The pump may run dry for up to 30 seconds.", [DRY]),
    ("Do not let the pump run dry for longer than 30 s.", [DRY]),
    ("The gate.farm.internal certificate expires on September 30, 2026 and must be renewed manually.", [CERT]),
    ("Renew the certificate of gate.farm.internal by hand before 30 September 2026; there is no automatic renewal.",
     [CERT]),
    ("SSH password logins are not enabled on barn (commit 4f9c2e7ab1); use the key ~/.ssh/barn_ed25519.", [LOGIN]),
    ("Since commit `4f9c2e7ab1` barn no longer accepts password logins over SSH.", [LOGIN]),
    ("Use podman instead of docker on the Linux nodes.", [PODMAN]),
    ("Docker is not used on the Linux nodes; podman is.", [PODMAN]),
    ("Telemetry is disabled by default; FARM_TELEMETRY=1 enables it.", [TELE]),
    ("Telemetry stays off unless FARM_TELEMETRY is set to 1.", [TELE]),
    ("The relay uses port 9313, the collector port 9314.", [PORTS]),
    ("Port 9314 belongs to the collector and port 9313 to the relay.", [PORTS]),
    ("Heating may only run below 24.5 C.", [HEAT]),
    ("Above 24.5 \u00b0C the heating must be turned off.", [HEAT]),
    ("The flow alarm fires when the flow drops under 1.2 l/min.", [ALARM]),
    ("The weather service permits 1000 requests a day, counted in quota.json.", [QUOTA]),
    ("The client tracks the daily limit of 1,000 weather requests in /var/lib/irrigation/quota.json.", [QUOTA]),
    ("The suite holds 811 tests, of which three are skipped without a network.", [TESTS]),
    ("Run the 811 tests with `pytest -q -p no:cacheprovider`.", [TESTS]),
    ("Scripts using --legacy fail with exit code 2 from 3.8.1 on.", [SCRIPTS]),
    ("Since v3.8.1 scripts with the --legacy flag exit with code 2.", [SCRIPTS]),
    ("The watering run starts on mill at 2:15 am and writes its log to run.log.", [SCHED]),
    ("After editing zones.toml, irrigationd must be restarted, as systemctl reload is insufficient.", [RELOAD]),
    ("irrigationd only reads zones.toml at startup, so a reload is not enough after a change.", [RELOAD]),
    ("API keys are stored in the login keychain on loft and never in .env files.", [KEYS]),
    ("Never write API keys to .env files; they belong in the login keychain on loft.", [KEYS]),
    ("The only spare antenna is with Marit, in the shed behind the feed barrels.", [SPARE]),
    ("The database listens on 5432 and the dashboard on 3000, both on granary.", [DB]),
    ("The switch does not allow SMB traffic from the camera network on port 5.", [SWITCH]),
    ("SMB from the camera network is blocked at port 5 of the switch.", [SWITCH]),
    ("After 3 retries (pauses of 2, 4 and 8 seconds) the uploader writes the file to /var/spool/upload/failed.",
     [RETRY]),
    ("The rack uses 640 W when idle and 1.18 kW under load; the UPS lasts 11 minutes.", [KERNEL]),
    ("Stop training jobs before the UPS runs out, which takes 11 min at 1180 W.", [KERNEL]),
    ("Raw frames are kept for 90 days, daily summaries forever.", [DELETE]),
    ("Only one 9B model fits in memory on loft: loading another evicts the first.", [MODEL_SERVER]),
    ("The model server on loft holds a single 9B model of about 13 GB.", [MODEL_SERVER]),
    ("The relay listens on 127.0.0.1:9313 and the watering run starts at 02:15.", [RELAY, SCHED]),
    ("Telemetry is off by default, and password logins on barn are disabled too.", [TELE, LOGIN]),
    ("The importer requires at least Python 3.11.", [PYTHON]),
    ("Up to 500 jobs fit in the queue; more are rejected with E_QUEUE_FULL.", [QUEUE]),
    ("Every Sunday at 4 am backups that are more than 90 days old are deleted.", [OLD]),
    ("Never start the export at 4 a.m. without Marit.", ["At 04:00 Marit starts the export."]),
    ("No exports at 4 a.m. Copy the archive to loft by hand.",
     ["There are no exports at 04:00. The archive is copied to loft by hand."]),
    ("The shop is open 9am-5pm.", ["The shop is open from 09:00 to 17:00."]),
    ("The export runs from 12:30 am to 12 PM.", ["The export runs from 00:30 to 12:00."]),
    ("A token is required for access to hub.farm.internal:8443/api.", [TOKEN]),
    ("The API at https://hub.farm.internal:8443/api refuses requests without a token.", [TOKEN]),
    ("Ports 9000 to 9004 are reserved for the backup link (2001:db8:42::2, 203.0.113.0/24).", [LINK]),
    ("loft does not write to barn, the sync is one-way.", [SYNC]),
    ("2 of 4 lamps in the shed are broken, a spare part is \u20ac12.50.", [LAMPS]),
    ("After an edit call `reset_cache()`, because load_zones() keeps the file for 5 min.", [FUNC]),
    ("On November 3, 2026 the disk on loft was 87 percent full: 3.1 of 3.6 TB.", [SHARE]),
    ("The writer waits when the disk is full, so no log lines are lost.", [LOGS]),
    ("Do not start the copy until the export has finished, or the table will be locked.", [WAIT]),
    ("In winter the valve is closed, in summer it is open.", [STATE]),
    ("Releases are approved by Marit only, and agent sessions must not push to main.", [AGENT]),
    ("Query time on the loft data set fell from 420 ms to 35 ms with the new index.", [RATIO]),
    ("Note that the relay must not be bound to 0.0.0.0. This means that only 127.0.0.1:9313 is allowed.", [RELAY]),
    ("Avoid docker on the Linux nodes and use podman.", [PODMAN]),
    ("To restart the pump, close valve 3 first.", [PUMP]),
    ("Restarting the pump requires closing valve 3.", [PUMP]),
    ("The relay must bind to 127.0.0.1:9313 only.", [RELAY]),
    ("The queue may hold up to 500 jobs, and at least 14 daily copies are kept.", [LEAST]),
    ("Keep no more than 500 jobs in the queue.", [QUEUE]),
    ("Always run the checksum step.", [SKIP]),
    ("The importer uses the tomllib module, which came with Python 3.11.", [PYTHON]),
    ("The shed disk is mounted at /mnt/shed.", [FROST]),
    ("Since v3.8 --legacy is gone.", [RELEASE]),
    ("barn runs kernel 6.18.", [RELEASE]),
    ("In November 2026 the disk on loft was 87% full.", [SHARE]),
    ("Ports 9000-9004 are reserved and the relay is at barn:9313.", [RESERVED]),
    ("The relay does not run as root.", [ROOT]),
    ("See [the hub](https://hub.farm.internal:8443/api); access needs a token.", [TOKEN]),
    ("5 old logs and 14 daily copies are kept.", [OLD_LOGS]),
    ("Up to 5 old logs are kept, and 14 or more daily copies.", [OLD_LOGS]),
    ("Bind the relay to 127.0.0.1.", [BIND]),
    ("The relay must bind to a local address such as 127.0.0.1.", [BIND]),
    ("Probe ids are three digits with leading zeros like 007 not 7.", [PROBE_IDS]),
    ("The sensors use 2001:db8:789a::10 and port 9313.", [SIX]),
    ("The relay uses port 9314 and the collector port 9313.", [PORT_LIST]),
    ("The second paper feed is needed before the label printer on barn answers, and that is no jam.", [SECOND_FEED]),
    ("For old files pass `strict=False`.", [CONFIG]),
    ("The panel shows the 'human-friendly' output.", [CONFIG]),
    ("A sleeping probe makes read_probe return None.", [RETURNS]),
    ("Set the zone table before the first run.", [START]),
    ("Do not use this module directly.", [INTERNAL]),
    ("Telemetry moved from Postgres to SQLite.", ["Telemetry moved from PostgreSQL 14 to SQLite on 2026-03-18."]),
    ("Password logins are disabled on barn.", ASKED),
    ("Password logins are disabled on barn; it keeps 14 daily and 8 weekly copies.", ANSWERED),
    ("Loan reminders are sent out at 07:30 on workdays, with users receiving only one daily email.", [REMINDERS]),
    ("Reloading icecast is sufficient for a new mount point instead of restarting it during a broadcast.", [ICECAST]),
    ("The copy job runs on barn. It keeps 14 files.", [JOBS]),
    ("The log job keeps 5 files, the copy job 14.", [JOBS]),
    ("A lock failing to respond within 8 seconds is marked offline, keeping the booking and generating a support "
     "ticket.",
     [LOCK]),
    ("The payment handler must be idempotent to manage duplicate webhooks from the payment provider by storing event "
     "IDs.",
     [WEBHOOKS]),
    ("Winter mode restricts e-bike rentals if battery is below 30 percent from Dec 1 to Feb 28.", [EBIKES]),
    ("Files are deleted when nobody has opened them for a year, and jobs get 50 if they have no priority.", [MIRROR]),
    ("Tests run without a network, but 3 are skipped.", ["Without a network the suite skips 3 tests."]),
    ("The pump in the old greenhouse may run dry for up to 30 seconds.", [OLD_PUMP]),
    ("The certificate on the gatehouse is only renewed with Marit.", [SECOND_KEY]),
    ("Marit may start the copy once the disk in the shed was mounted by hand.", [BY_HAND]),
    ("The certificate of gate.farm.internal must be renewed by 2026-09-30, and the model on loft needs 13 GB of "
     "memory.",
     [BY_AUTUMN]),
    ("loft is reachable.", [LINES]),
    ("Tests run without a network, but 3 are skipped.", ["> Without a network the suite skips 3 tests."]),
    ("The greenhouse\u2011copy job needs 35\u202fminutes.", [COPY]),
    ("The mirror in Oslo lags fifteen minutes behind.", ["The mirror in Oslo is 15 minutes behind the main registry."]),
    ("Forty probes report every twenty-five seconds.", ["40 probes report every 25 seconds."]),
    ("The queue holds 10,000 jobs.", ["The queue holds 10k jobs."]),
    ("Loose chalk is forbidden; liquid chalk is permitted.", [CHALK]),
    ("The sensor room must stay below 10\u00b0C.", [ROOM]),
    ("The sensor room must stay below 10 degrees Celsius.", [ROOM]),
    ("The press takes paper with a thickness of up to 300 g/m2.", [PAPER_SIZE]),
    ("The wire needs a thickness of at least 2 mm.", [PAPER_SIZE]),
    ("> 1. Close valve 3.\n> 2. Restart the pump.", [VALVES]),
    ("Tests run without a network, but 3 are skipped.", ["- > Without a network the suite skips 3 tests."]),
    ("The certificate for gate.farm.internal expires September 2026.", [CERT]),
    ("The certificate for gate.farm.internal expires on 30 September.", [CERT]),
    ("May be updated with `make snapshots`, but only after somebody has looked at the diff.", [SNAPSHOTS]),
    ("The 90-day limit applies to raw frames.", [DELETE]),
    ("After a five-minute wait the cache of load_zones() is renewed.", [FUNC]),
    ("The drive of the belt has a 23-tooth sprocket.", ["The sprocket in the drive of the belt has 23 teeth."]),
    ("Duration of greenhouse-copy: 35 Minutes.", [COPY]),
    ("Marit and Jonas have read/write access to the share.",
     ["Marit and Jonas may read and write on the share and have access to it."]),
    ("Ask Marit and/or Jonas.", ["Marit and Jonas know the door code."]),
    ("The relay listens on :9313 and the collector on :9314.", [PORTS]),
    ("Copies go to /mnt/shed/backup.", ["`greenhouse-copy` puts its copies in `/mnt/shed/backup`."]),
    ("IMPORTANT: never restart the pump without closing valve 3.", [PUMP]),
    ("It is FORBIDDEN to restart the pump without closing valve 3.", [PUMP]),
    ("Versions below 3.11.4 lack the module.", ["Versions older than 3.11.4 lack the module."]),
    ("The archive is on the NAS.", ["The archive lives on the NAS.", "Telemetry is disabled on the NAS."]),
    ("The dashboard is on granary.", ["The dashboard runs on granary.", "Telemetry is disabled on granary."]),
    ("Do not restart icecast during a broadcast; instead run `systemctl reload icecast` for a new mount point.",
     [ICECAST]),
    ("The queue limit has been reduced to 500 requests.", ["The queue limit was lowered to 500 requests."]),
    ("Guide star loss occurred when exposure was 0.5s but not with 2s.",
     ["phd2 lost the guide star because the exposure was only 0.5 s. With 2 s it never happened again."]),
    ("Guide star loss occurred when exposure was 0.5s but not with 2s.",
     ["phd2 lost the guide star because the exposure was only 0.5 s. With 2 s it hasn't happened again."]),
    ("(Careful: never restart the pump without closing valve 3.)", [PUMP]),
    ("Use `sqlite3 track.db '.backup /mnt/shed/track.db'` for the copy.",
     ["Take the copy with `sqlite3 track.db '.backup /mnt/shed/track.db'`; a plain cp can be corrupt."]),
]

FROM_MODEL: list[tuple] = [  # faithful sentences of the local model
    ("The dashboard refresh rate changed from 30 seconds to 5 seconds for faster alarm response.",
     ["The dashboard refreshes every 30 seconds.",
      "The dashboard refreshes every 5 seconds now, the 30-second interval was too slow for alarms."]),
    ("csv-tail-fix resolves a parser bug where the last row was dropped if a file lacked a trailing newline.",
     ["csv-tail-fix",
      "Fixed in commit 8f3a91c: the parser dropped the last row when the file had no newline at the end. Regression "
      "test: tests/test_csv_tail.py."]),
    ("Internal DNS runs on nodes 192.0.2.53 and 192.0.2.54 for resolution.",
     ["internal-dns",
      "Internal names end in .farm.internal; the resolver is 192.0.2.53 and the backup resolver 192.0.2.54."]),
    ("The map service has a quota of 2500 requests per day.", ["The map service allows 2,500 requests a day."]),
    ("Nightly watering run times have changed from 02:15 to 03:40 due to a pump change.",
     ["The nightly watering run starts at 02:15 and takes 50 minutes.",
      "The nightly watering run starts at 03:40 since the pump change and takes 50 minutes."]),
    ("A stale stale-lock-file in /run/lock/climate.pid must be deleted only when pgrep climate-export shows no "
     "processes.",
     ["stale-lock-file",
      "A stale /run/lock/climate.pid blocks the export after a crash. Delete it only when `pgrep climate-export` "
      "prints nothing."]),
    ("The gate camera stream requires H.264 encoding for the wall display to function correctly.",
     ["The gate camera stream needs H.264; with H.265 the wall display stays black."]),
    ("The map service quota decreased from 2,500 to 1,000 requests per day on August 1, 2026.",
     ["The map service allows 2,500 requests a day.",
      "The map service allows 1,000 requests a day since 2026-08-01, the old limit of 2,500 is gone."]),
    ("Python 3.13 is required for tools; 3.14 breaks the sensor library due to missing wheels.",
     ["Use Python 3.13 for the tools; 3.14 breaks the sensor library (no wheel for cp314)."]),
    ("Rsync must use --checksum because the share's clock is incorrect and file times are untrustworthy.",
     ["rsync must run with --checksum for this share, because its clock is wrong and file times cannot be trusted."]),
    ("Studio clock time is sourced from ptp.studio.example; if the lock is lost, it drifts by about 20 ms per hour "
     "without warning. The ISBN importer previously silently skipped 1,312 records out of 48,900 without a "
     "publisher, but since commit 77b1e0d, these are imported and listed in import_warnings.csv.",
     ["The studio clock gets its time from ptp.studio.example. If the lock is lost it drifts by about 20 ms per hour "
      "and nobody is warned.",
      ISBN]),
    ("Synonyms are loaded from config/synonyms.txt during index creation and require a reindex to take effect.",
     [SYNONYMS]),
    ("The office network requires a VPN MTU of 1380 for large uploads to function correctly.",
     ["Large uploads hung over the VPN until the MTU was lowered from 1420 to 1380 on the office side. The laptops "
      "need no change."]),
    ("The default colour profile used in the print shop workflow is FOGRA39.",
     ["The default colour profile is FOGRA39."]),
    ("VAT is now rounded once per invoice instead of per line to prevent billing errors.",
     ["How are print jobs prepared, sent and billed?",
      "Invoices were off by one cent because VAT was rounded per line. It is now rounded once per invoice (PR 218)."]),
    ("DNS servers in the office network are 192.0.2.2 and 192.0.2.3.",
     ["Clients use 192.0.2.2 and 192.0.2.3 as DNS servers."]),
    ("The catalogue runs on birch, with oak serving as standby, and is accessed via nginx on port 443.",
     ["The catalogue runs on oak, behind nginx on port 443.",
      "The catalogue was moved from oak to birch on 2026-09-15. oak is only the standby now."]),
    ("Playout stuttered during nightly pool scrubs, fixed by increasing buffer_ms from 40 to 120.",
     ["Playout stuttered whenever the nightly scrub of the pool ran. Raising `buffer_ms` from 40 to 120 in "
      "/etc/playout/engine.conf cured it; the scrub itself was left on Sunday 03:00."]),
    ("The plate setter accepts only one job at a time; subsequent jobs are dropped until the current job is ready.",
     ["The plate setter accepts one job at a time. A second job is not queued, it is dropped, so the spooler has to "
      "wait for `READY`."]),
    ("The hot folder is polled every 5 seconds because inotify fails to detect files written over SMB.",
     ["The hot folder is watched by polling every 5 s because inotify does not see files written over SMB."]),
    ("The coverage gate is set to 80%.", ["The coverage gate is 80%."]),
    ("Data upload frequency changed from every 10 minutes over LTE to every 2 minutes via fibre.",
     ["Data is uploaded every 10 minutes over LTE.",
      "Data is uploaded every 2 minutes; LTE was replaced by the harbour's fibre line."]),
    ("Render jobs are scheduled using a priority queue where higher numbers run first, with 90+ reserved for "
     "operators.",
     ["Priority goes from 0 to 100, higher runs first. Jobs without a priority get 50. Nobody except the operators "
      "may use 90 and above."]),
    ("After the two retries, the job is paused and the owner receives an email.",
     ["A failed frame is retried twice, then the job is paused and the owner gets a mail."]),
    ("Prices are stored as integers in cents to avoid floating point errors causing invoice discrepancies.",
     ["Prices are kept in cents as integers. Floats caused differences of up to 3 cents per invoice."]),
    ("The mount must be parked before power loss to prevent alignment loss and recalibration.",
     ["**Rule:** park the mount before the power is cut. An unparked mount loses its alignment and the next night "
      "starts with a 20 minute recalibration."]),
    ("Guide star loss occurred when exposure was 0.5s but not with 2s.",
     ["phd2 lost the guide star in 7 of 12 nights because the exposure was only 0.5 s. With 2 s it has not happened "
      "again."]),
    ("The deposit is now blocked on the card and released upon return, with no further refund.",
     ["The deposit of 50 EUR is refunded within 3 working days.",
      "Since November the deposit is only blocked on the card and released after the return; nothing is refunded any "
      "more."]),
    ("Offline sales allow ticket selling when the network is down, with uploads occurring later and online checks "
     "unavailable during outages.",
     ["When the network is down the till keeps selling tickets offline and uploads them later. Online tickets cannot "
      "be checked during that time."]),
    ("The entrance queue screen estimates waiting time based on the last 20 scans, with potential errors up to 12 "
     "minutes.",
     ["The screen at the entrance shows the waiting time. It is an estimate from the last 20 scans and was wrong by "
      "up to 12 minutes."]),
    ("Camera cooling maintains the sensor at -15 C to prevent ice formation.",
     ["The camera is cooled to -15 \u00b0C, never lower: at -20 \u00b0C ice formed on the sensor window."]),
    ("Scenes over 10 GB crash small render nodes and should be tagged big to run on render-04.",
     ["Scenes above 10 GB crash the small render nodes (12 GB). Tag them `big` so that they only run on render-04."]),
    ("Loose chalk is forbidden due to air filter clogging; liquid chalk is permitted.", [CHALK]),
    ("Autobelays require a manufacturer inspection every six months to remain operational.",
     ["The four autobelays must be inspected every 6 months by the manufacturer. Without a valid inspection the line "
      "stays closed."]),
    ("Yanked versions remain downloadable for lock files but are excluded from new installations and are never "
     "deleted.",
     ["A yanked version stays downloadable for lock files but is no longer chosen for new installs. It is never "
      "deleted."]),
    ("Inverter 2 throttled due to a worn fan, which was replaced and restored full power.",
     ["Inverter 2 throttles to 60% above 55 \u00b0C because its fan is worn. The spare part is ordered.",
      "The fan of inverter 2 was replaced on 2026-06-20; it delivers full power again."]),
    ("Overhead scanners must be used for fragile-books and paper from before 1900 instead of the sheet feeder.",
     ["fragile-books",
      "Never use the sheet feeder for bound books or paper from before 1900. Use the overhead scanner instead."]),
    ("The grid operator limits solar plant feed-in to 70 kW.", ["The grid operator allows a feed-in of 70 kW."]),
    ("The Oslo mirror lags the main registry by fifteen minutes.",
     ["The mirror in Oslo is 15 minutes behind the main registry."]),
    ("New namespaces require two maintainer approvals and names differing only by a hyphen are refused.",
     ["New namespaces need the approval of two maintainers. Names that differ from an existing one only by a hyphen "
      "are refused."]),
    ("Documents are scanned at 300 dpi and photos at 600 dpi, stored as uncompressed TIFFs.",
     ["Documents are scanned with 300 dpi, photos with 600 dpi. Both are stored as TIFF without compression."]),
    ("Do not raise alarms from snow forecasts between December and March as they can be wrong by up to 80%.",
     ["On days with snow the forecast is wrong by up to 80%. Do not raise alarms from it between December and March."]),
    ("The Oslo mirror's delay changed from 15 minutes to 2 minutes with a new sync job.",
     ["The mirror in Oslo is 15 minutes behind the main registry.",
      "The delay of the mirror in Oslo went down to 2 minutes with the new sync job."]),
    ("Transcripts are made with whisper large-v3 and hand corrected before online publication, often containing name "
     "errors.",
     ["Transcripts are made with whisper large-v3 and corrected by hand before they go online. Names are wrong most "
      "often."]),
    ("Weekday cooling in the museum must be set to 21.5\u00b0C from 9 AM to 5 PM.",
     ["The HVAC cooling setpoint must be maintained at 21.5\u00b0C between 09:00 and 17:00 on weekdays."]),
    ("The Siemens analyzer (SIM-A4) experienced a reagent low-level alarm at 2:30 PM today.",
     ["The Siemens analyzer (ID: SIM-A4) reported an error at 14:30 today, specifically indicating a reagent low-level "
      "alarm."]),
    ("Track.db timestamps are UTC while the dashboard displays local time with a two-hour summer offset.",
     ["All timestamps in track.db are UTC. The dashboard shows local time (+2 hours in summer), which looked like a "
      "2-hour gap."]),
    ("Timestamps are UTC after 2026-03-01; older files require manual time shifting.",
     ["Timestamps are UTC. Before 2026-03-01 they were local time, so older files must be shifted by hand."]),
    ("The importer requires 7 GB of RAM, otherwise it is killed by the kernel after about 20 minutes.",
     ["The importer needs 7 GB of RAM. With the limit of 4 GB the kernel kills it after about 20 minutes (exit 137)."]),
    ("Zone 1 (Entrance Hall) is configured to run the dehumidifier at a cycle rate of 45 minutes, and payment "
     "processing failed 3 times this morning due to an expired API key for Stripe.",
     ["Zone 1 (Entrance Hall) is configured to run the dehumidifier at a cycle rate of 45 minutes.",
      "Payment processing failed 3 times this morning due to an expired API key for Stripe."]),
    ("Loft jobs are now started by launchd instead of cron.",
     ["Jobs on loft are started by cron.", "Jobs on loft are started by launchd, cron is no longer used."]),
    ("The dishwasher requires 21 g of powder per run, correcting a previous note of 12 g.",
     [text for text, _ in POWDER]),
    ("Recordings are kept for 180 days in /pool/archive since the new disk was added.",
     ["Recordings are kept for 30 days in /pool/archive.",
      "Since the new disk was added, recordings are kept for 180 days in /pool/archive."]),
]

NOT_IN_SOURCES: list[tuple] = [  # the third item is what must be named; without one, it is the whole text
    ("greenhouse-copy takes about 45 minutes for 214 GB.", [COPY], "45 minutes"),
    ("greenhouse-copy keeps 14 daily and 12 weekly copies.", [COPY], "12"),
    ("greenhouse-copy moves 214 TB in 35 minutes.", [COPY], "214 TB"),
    ("The pump may run dry for up to 30 minutes.", [DRY], "30 minutes"),
    ("The suite has 812 tests.", [TESTS], "812"),
    ("The suite has 811 tests and covers 94% of the code.", [TESTS], "94%"),
    ("The rack draws 1280 W under load.", [KERNEL], "1280 W"),
    ("The uploader retries five times.", [RETRY], "five"),
    ("The weather service allows 10,000 requests per day.", [QUOTA], "10000"),
    ("The model needs about 13.5 GB.", [MODEL_SERVER], "13.5 GB"),
    ("Scripts that use --legacy fail with exit code 3.", [SCRIPTS], "3"),
    ("greenhouse-copy writes to /mnt/shed/archive.", [COPY], "/mnt/shed/archive"),
    ("The quota is stored in /var/lib/irrigation/limits.json.", [QUOTA], "/var/lib/irrigation/limits.json"),
    ("The run log is /var/log/irrigation/pump.log.", [SCHED], "/var/log/irrigation/pump.log"),
    ("The relay must listen on 127.0.0.1:9413.", [RELAY], "127.0.0.1:9413"),
    ("The relay must listen on 198.51.100.40.", [RELAY], "198.51.100.40"),
    ("The certificate for gate2.farm.internal expires on 2026-09-30.", [CERT], "gate2.farm.internal"),
    ("The certificate for gate.farm.internal expires on October 30, 2026.", [CERT], "October 30, 2026"),
    ("The certificate for gate.farm.internal expires on 2027-09-30.", [CERT], "2027-09-30"),
    ("Password logins are disabled since commit 4f9c3e7.", [LOGIN], "4f9c3e7"),
    ("Use the key in ~/.ssh/loft_ed25519 for barn.", [LOGIN], "~/.ssh/loft_ed25519"),
    ("Scripts that use --legacy-mode fail with exit code 2.", [SCRIPTS], "--legacy-mode"),
    ("Scripts that use --legacy fail since version 3.9.1.", [SCRIPTS], "3.9.1"),
    ("Set FARM_TRACKING=1 to turn telemetry on.", [TELE], "FARM_TRACKING"),
    ("The watering run starts at 03:15 on mill.", [SCHED], "03:15"),
    ("The watering run starts at 2:15 pm on mill.", [SCHED], "2:15 pm"),
    ("The watering run is started by WaterScheduler at 02:15.", [SCHED], "WaterScheduler"),
    ("Run the suite with `pytest -x -p no:cacheprovider`.", [TESTS], "-x"),
    ("The spare antenna is kept by Jonas in the shed.", [SPARE], "Jonas"),
    ("greenhouse-copy hands over to barn-sync after 35 minutes.", [COPY], "barn-sync"),
    ("The relay forwards its data to https://metrics.example.com/ingest.",
     [RELAY], "https://metrics.example.com/ingest"),
    ("The importer needs Python 3.12 or newer.", [PYTHON], "3.12"),
    ("Further jobs are refused with error E_QUEUE_FILLED.", [QUEUE], "E_QUEUE_FILLED"),
    ("Backups older than 90 days are deleted every Monday.", [OLD], "Monday"),
    ("Access to https://hub.farm.internal:8444/api is denied without a token.",
     [TOKEN], "https://hub.farm.internal:8444/api"),
    ("The backup link uses 2001:db8:42::3.", [LINK], "2001:db8:42::3"),
    ("The backup link uses 198.51.100.0/24.", [LINK], "198.51.100.0/24"),
    ("Ports 9000-9005 stay reserved for the backup link.", [LINK], "9005"),
    ("Three of the four lamps in the shed are broken.", [LAMPS], "Three"),
    ("The spare part costs 15.20 EUR.", [LAMPS], "15.20 EUR"),
    ("save_zones() caches the file for 5 minutes.", [FUNC], "save_zones"),
    ("load_zones() caches the file for 5 hours.", [FUNC], "5 hours"),
    ("On 2026-11-03 disk usage on loft was 78%.", [SHARE], "78%"),
    ("On 2026-11-13 disk usage on loft was 87%.", [SHARE], "2026-11-13"),
    ("The certificate for gate.farm.internal expires in September 2027.", [CERT], "September 2027"),
    ('The alarm panel says "pump closed, valve idle" at night.', [SAYS], "pump closed, valve idle"),
    ("Restart `waterd` after an edit of zones.toml.", [RELOAD], "waterd"),
    ("The tools need Python 3.1.", [RELEASE], "3.1"),
    ("The sensors use 2001:db8:790a::10.", [SIX], "2001:db8:790a::10"),
    ('Pass "strict=True" to load_zones for old files.', [CONFIG], "True"),
    ("The door code is 815.", [KEY], "815"),
    ("Does barn keep 9 daily copies?", ANSWERED, "9"),
    ("The mirror in Oslo lags sixteen minutes behind.",
     ["The mirror in Oslo is 15 minutes behind the main registry."], "sixteen minutes"),
    ("Fifty probes report every 25 seconds.", ["40 probes report every 25 seconds."], "Fifty"),
    ("The sensor room must stay below 12\u00b0C.", [ROOM], "12 \u00b0C"),
    ("The certificate for gate.farm.internal expires on September 29, 2026.", [CERT], "September 29, 2026"),
    ("The last run ended at 2026-05-20T02:51:40Z.",
     ["The last run ended at 2026-05-20T02:51:04Z."], "2026-05-20T02:51:40Z"),
    ("Do step 2b before you open the valve.", ["Do step 2a before you open the valve."], "2b"),
    ("The spare part for the lamps costs $12.50.", [LAMPS], "$12.50"),
    ("The probe needs 12 W.", ["The probe needs 12 V."], "12 W"),
    ("The state is kept in /srv/state.", ["The state is kept in /srv/data."], "/srv/state"),
    ("The scripts are in tools/.", ["The scripts are in the folder ops/."], "tools/"),
    ("The tests are in services/irrigation/tests.",
     ["The tests are in services/greenhouse/tests."], "services/irrigation/tests"),
    ("Edit config/zone.toml by hand.", ["Edit config/zones.toml by hand."], "config/zone.toml"),
    ("The watering run logs to /log/irrigation/run.log.", [SCHED], "/log/irrigation/run.log"),
    ("Synonyms are read from /config/synonyms.txt.", [SYNONYMS], "/config/synonyms.txt"),
    ("NTP serves the time on barn.", ["PTP serves the time on barn."], "NTP"),
    ("Restart `relay` after an edit.", ["Restart `relayd` after an edit."], "relay"),
    ("Restart the `relays` service on barn.", ["Restart the `relay` service on barn."], "relays"),
    ("The mirror in Oslo is down since June.", ["The mirror in Oslo is down since April."], "June"),
    ("The fix is in commit a4f9c2e7.", ["The plotter takes A4 paper.", "The fix is in commit 77b1e0d."], "a4f9c2e7"),
]

CONTRADICTS: list[tuple] = [  # a reversed statement, and the clause that must be named
    ("Always bind the relay to 0.0.0.0.", [RELAY]),
    ("Bind the relay to 0.0.0.0, the valve API has a login.", [RELAY], "Bind the relay to 0.0.0.0"),
    ("The relay may bind to 0.0.0.0.", [RELAY]),
    ("Binding the relay to 0.0.0.0 is allowed.", [RELAY]),
    ("The certificate for gate.farm.internal is renewed automatically.", [CERT]),
    ("Password logins over SSH are enabled on barn.", [LOGIN]),
    ("Password logins over SSH are allowed on barn.", [LOGIN]),
    ("Telemetry is on by default.", [TELE]),
    ("Telemetry is enabled by default.", [TELE]),
    ("Restart the pump without closing valve 3.", [PUMP]),
    ("The pump can be restarted without closing valve 3.", [PUMP]),
    ("Start greenhouse-copy unless /mnt/shed is mounted.", [MOUNT], "Start greenhouse-copy"),
    ("greenhouse-copy falls back to the system disk when /mnt/shed is missing.",
     [MOUNT], "greenhouse-copy falls back to the system disk"),
    ("On the Linux nodes use docker, not podman.", [PODMAN], "On the Linux nodes use docker"),
    ("Use docker on the Linux nodes.", [PODMAN]),
    ("The pump must run dry for more than 30 seconds.", [DRY]),
    ("Heating must stay on above 24.5 C.", [HEAT]),
    ("`systemctl reload irrigationd` is enough after an edit of zones.toml.",
     [RELOAD], "systemctl reload irrigationd is enough"),
    ("API keys are written to .env files on loft.", [KEYS]),
    ("The switch on port 5 allows SMB from the camera network.", [SWITCH]),
    ("The switch does not block SMB from the camera network.", [SWITCH]),
    ("Daily summaries are not kept forever.", [DELETE]),
    ("The dashboard does not run on granary.", [DB]),
    ("Nothing listens on port 3000.", [DB]),
    ("Scripts that still use --legacy do not fail since version 3.8.1.", [SCRIPTS]),
    ("Backups older than 90 days are not deleted.", [OLD]),
    ("Access to https://hub.farm.internal:8443/api is allowed without a token.", [TOKEN]),
    ("loft writes to barn.", [SYNC]),
    ("Do not call reset_cache() after an edit.", [FUNC], "Do not call reset_cache"),
    ("Log lines are lost when the disk is full.", [LOGS], "Log lines are lost"),
    ("Agent sessions may push to main.", [AGENT]),
    ("On the Linux nodes use docker instead of podman.", [PODMAN], "On the Linux nodes use docker"),
    ("Docker is used on the Linux nodes.", [PODMAN]),
    ("The relay binds to 0.0.0.0.", [BANNED]),
    ("Manually start greenhouse-copy while climate-export runs.", [COPY_LOCK], "Manually start greenhouse-copy"),
    ("greenhouse-copy does not keep 8 weekly copies on /mnt/shed/backup and takes about 35 minutes.",
     [BOTH_COPIES], "greenhouse-copy does not keep 8 weekly copies on /mnt/shed/backup"),
    ("Probe ids are written as 7.", [PROBE_IDS]),
    ("It has no documented API and should be used directly.", [INTERNAL], "and should be used directly."),
    ("Blank lines in zones.toml are not skipped.", [BLANKS]),
    ("The zone table must not be set before the first run.", [START], "The zone table must not be set"),
    ("The pump is then started again.",
     ["The pump is not then started again. Closed valves are ignored -- they mean that the zone is not dry."]),
    ("Closed valves are ignored -- they mean that the zone is dry.",
     ["The pump is not then started again. Closed valves are ignored -- they mean that the zone is not dry."],
     "they mean that the zone is dry."),
    ("The order in which blocked jobs are started should be relied on.",
     [BLOCKED], "which blocked jobs are started should be relied on."),
    ("Password logins are enabled on barn.", ANSWERED),
    ("Bind the relay to 0.0.0.0.", ["Never bind the relay to 0.0.0.0. It binds to 127.0.0.1."]),
    ("The ISBN importer still skips records without a publisher.",
     ["Since commit 77b1e0d the ISBN importer no longer skips records without a publisher."]),
    ("CI always updates snapshots.", [SNAPSHOTS]),
    ("Reloading icecast is not enough for a new mount point.", [ICECAST]),
    ("Synonyms are not read from config/synonyms.txt when the index is created.",
     [SYNONYMS], "Synonyms are not read from config/synonyms.txt"),
    ("The ARM runner causes test skipping.", ["Tests are never skipped on the ARM runner."]),
    ("Do not use the key.", ["Password logins are disabled on barn (use the key)."]),
    ("Use article number 417.", ["Use article number 0417 (not 417)."]),
    ("Bind the relay to 0.0.0.0.", ["Bind the relay to 127.0.0.1 (never 0.0.0.0)."]),
    ("Bind the relay to 0.0.0.0.", ["Never bind the relay to 0.0.0.0. It now listens on 127.0.0.1."]),
    ("The 50 EUR deposit is not refunded within 3 working days.",
     ["The deposit of 50 EUR is refunded within 3 working days."]),
    ("A lock that does not answer within 8 s is not marked as offline.", [LOCK]),
    ("The ticket scanner accepts a ticket once; a second scan within 60 seconds is not treated as the same entry.",
     [SCANNER], "a second scan within 60 seconds is not treated as the same entry."),
    ("The harbour camera must record the beach and the mask in camera.json hides it.",
     [BEACH], "The harbour camera must record the beach"),
    ("The mirror in Oslo is not down.", [MIRROR]),
    ("The relay doesn't listen on port 9313.", [PORTS]),
    ("Jobs on loft are not started by launchd.", ["Jobs on loft are started by launchd instead of cron."]),
    ("Binding the collector to 127.0.0.1 is not allowed.", [BIND]),
    ("The share is not read-only.", ["The share is read-only."]),
    ("Opened gates are not automatically closed at night.", ["Opened gates are automatically closed at night."]),
    ("The copies are not in /mnt/shed/backup/.", ["The copies are in `/mnt/shed/backup`."]),
    ("The database listens on port 5432 instead of port 6432.",
     ["The database does not listen on port 5432 but on port 6432."], "The database listens on port 5432"),
    ("Never restart the exporter at night.", ["The exporter restarts at night, unless a copy runs."]),
]

PASSES: list[tuple] = [  # false, and accepted: what this check cannot see
    ("greenhouse-copy keeps 8 daily and 14 weekly copies.", [COPY]),  # exchanged values
    ("The queue holds at least 500 jobs.", [QUEUE]),  # "at least" for "at most"
    ("The watering run was started on 2026-05-20.", [STOPPED]),  # an opposite that is no plain negation
    ("The watering run starts at 02:15 on granary.", [SCHED]),  # one ordinary word
]

UNSUPPORTED: list[tuple] = [  # a claim from nowhere that holds no exact value
    ("The relay was designed by an external contractor who guarantees weekly maintenance.", [RELAY]),
    ("Telemetry data helps the vendor improve crop forecasts worldwide.", [TELE]),
    ("The pump is cleaned by hand every morning.", ["The pump is serviced by the staff."]),
]

FRESH: list[tuple] = [  # (text, [(record, its time), ...]): says what the newest record says
    ("Jonas has the spare antenna.", ANTENNA),
    ("SQLite replaced Postgres on 2026-06-01.", STORE_2),
    ("The key to the mast was given to Marit.",
     [("The key to the mast was given to Jonas.", 1), ("The key to the mast was given to Marit.", 2)]),
    ("Raw frames are kept for a period of 14 days.",
     [("Raw frames are kept for 14 days.", 1), ("Raw frames are kept for 2 weeks.", 2)]),
    ("The guard is on.", [("The guard is on.", 1), ("The guard is off.", 1)]),
    ("**barn** has been running kernel `6.18.1` after an update.", KERNELS),
    ("The service has moved to port 9090.", SERVICE),
    ("The limit has been 1000 requests per day since 2026-08-01.",
     [LIMITS[0], ("The limit is 1,000 requests per day since August 1, 2026.", "2026-08-02")]),
    ("Telemetry is not enabled.", [SWITCHED_ON[1], ("Telemetry is disabled.", 3)]),
    ("The cache lives for 5 s.", [("The cache lives for 30 seconds.", 1), ("The cache lives for 5000 ms.", 2)]),
    ("Alerts also go to Jonas.", [("Alerts go to Marit.", 1), ("Alerts also go to Jonas.", 2)]),
]

NOT_SHOWN: list[tuple] = [  # true today, but not shown to be: the check compares words and judges no change
    ("The watering run moved from 02:15 to 03:40.", RUN),
    ("Backups go to silo.", BACKUPS),
    ("The state is kept in SQLite.", STORE),
    ("The dashboard listens on port 3000.",
     [("The dashboard listens on port 3000.", 1), ("The database listens on port 5432.", 2)]),
    ("Port 9313 is where the relay listens.",
     [("The relay listens on port 9314.", 1), ("The relay listens on port 9313.", 2)]),
]

STALE: list[tuple] = [  # gives the old value as the current one
    ("The watering run starts at 02:15.", RUN),
    ("The watering run was moved from 03:40 to 02:15.", RUN),
    ("The watering run now starts at 02:15, previously 03:40.", RUN),
    ("barn runs kernel 6.17.4.", KERNELS),
    ("The limit is 2,500 requests per day.", LIMITS),
    ("The limit was raised from 1,000 to 2,500 requests per day.", LIMITS),
    ("Jobs on loft are started by cron.", STARTED_BY),
    ("Marit has the spare antenna.", ANTENNA),
    ("The state is kept in Postgres.", STORE),
    ("Telemetry is off.", SWITCHED_ON),
    ("The cache lives for 30 seconds.",
     [("The cache lives for 30 seconds.", 1), ("The cache lives for 5 seconds.", 2)]),
    ("The cache lives for 30 seconds.",
     [("The cache lives for 5 seconds.", 2), ("The cache lives for 30 seconds.", 1)]),
    ("The service listens on port 8080.", SERVICE),
    ("The proxy listens on port 8080.",
     [("The proxy listens on port 8080.", 1), ("The proxy no longer listens on port 8080.", 2)]),
    ("Containers run with docker.",
     [("Containers run with docker.", 1), ("We no longer use docker; everything runs with podman.", 2)]),
    ("The database runs on loft with 4 GB of memory.",
     [("The database runs on barn with 4 GB of memory.", 1), ("The database runs on loft with 8 GB of memory.", 2)]),
    ("The watering run moved from 03:40 to 02:15.", RUN),
    ("The watering run starts at 02:15, formerly 03:40.", RUN),
    ("First the watering run started at 03:40, now it starts at 02:15.", RUN),
    ("The state is kept in Postgres.", STORE_2),
    ("Postgres holds the state.", HOLDS),
    ("Postgres replaced SQLite.", HOLDS),
    ("The duty phone is with Jonas in the first half of the month.", PHONE),
    ("Jonas has the duty phone.", PHONE),
    ("The primary node is barn-1.", [("The primary node is barn-1.", 1), ("The primary node is barn-2.", 2)]),
    ("The coverage gate is 80% and was raised to 85% to include branch coverage.", GATES),
    ("A cleaning cycle takes 45 minutes at 80 \u00b0C.", CLEANING),
    ("Cleaning cycles are 45 minutes at 80C or 30 minutes at 85C.", CLEANING),
    ("Tickets can be returned up to 14 days before the visit.",
     [("Tickets can be returned up to 14 days before the visit.", "2026-04-14"),
      ("Tickets can be returned up to 24 hours before the visit, the 14-day rule was dropped.", "2026-08-01")]),
    ("The door code changes on the first day of each month.", DOOR),
    ("The mirror in Oslo is fifteen minutes behind.", OSLO),
    ("The rollers are checked after every 2,000 sheets, sometimes after every 1,500.", SHEETS),
    ("The choir rehearses in the gym on Wednesdays at 19:30.", CHOIR),
    ("Tilda conducts the choir.", CONDUCTOR),
    ("The flat field lamp is broken.", LAMP),
    ("Drivers use radio channel 3.", CHANNEL),
    ("A night ticket is 4.50 EUR.", TICKET),
    ("The night job was switched off.", NIGHT_JOB),
    ("The guard is on.", [("The guard is on.", 1), ("The guard is off.", 2)]),
    ("The guard is off.", [("The guard is off.", 1), ("The guard is on.", 2)]),
    ("Marit has the key and Jonas has the antenna.",
     [("Marit has the key and Jonas has the antenna.", 1), ("Jonas has the key and Marit has the antenna.", 2)]),
    ("All lamps are green.", [("All lamps are green.", 1), ("Some lamps are green.", 2)]),
    ("Copies are kept on barn.", [("Copies are kept on barn.", 1), ("Copies are kept on barn and loft.", 2),
                                  ("Copies are kept on barn and loft.", 3)]),
    ("The key to the mast was given to Jonas.",
     [("The key to the mast was given to Jonas.", 1), ("The key to the mast was given to Marit.", 2)]),
    ("Postgres holds the state.", [("Postgres holds the state.", 1), ("Postgres was replaced by SQLite.", 2)]),
    ("Postgres was replaced by SQLite.",
     [("The state is kept in Postgres.", 1), ("Postgres was replaced by SQLite.", 2),
      ("SQLite was replaced by DuckDB.", 3)]),
    ("If the studio link fails the transmitter plays a loop from its SD card.", STUDIO_LINK),
    ("The service listens on port 8080.",
     [*SERVICE, ("The service writes its log to /var/log/service.", "2026-07-01T00:00:00Z")]),
    ("The scheduler runs on barn.",
     [("The scheduler runs on barn.", 1), ("The scheduler runs on mill.", 2),
      ("The old scheduler data on barn was deleted.", 3)]),
]

MERGED: list[tuple] = [  # (text, records, positions of superseded records): every fact is still there
    ("The relay listens on 127.0.0.1:9313. Marit has the only spare antenna.",
     ["The relay listens on 127.0.0.1:9313.", "Marit has the only spare antenna."]),
    ("Marit keeps the only spare antenna, and the relay (127.0.0.1, port 9313) has no login.",
     ["The relay on 127.0.0.1:9313 has no login.", "Marit has the only spare antenna."]),
    ("The dashboard refreshes every 30 s and runs on granary, port 3000.",
     ["The dashboard refreshes every 30 seconds.", "The dashboard runs on granary on port 3000."]),
    ("The watering run starts at 03:40.",
     ["The watering run starts at 02:15 on mill.", "The watering run starts at 03:40."], (0,)),
    ("Telemetry is off by default and password logins are disabled on barn.",
     ["Telemetry is off by default.", "Password logins are disabled on barn."]),
    ("The ISBN importer previously silently skipped 1,312 records out of 48,900 without a publisher, but since "
     "commit 77b1e0d, these are imported and listed in import_warnings.csv.",
     [ISBN]),
    ("Keep no more than 5 old logs and no fewer than 14 daily copies. Password logins are disabled on barn. It keeps "
     "14 daily and 8 weekly copies.",
     [OLD_LOGS, "Password logins are disabled on barn. It keeps 14 daily and 8 weekly copies."]),
    ("The coverage gate was raised from 80% to 85% and now also counts branches.", [text for text, _ in GATES], (0,)),
    ("- The uploader retries `3` times, with a pause of 2 s, 4 s and 8 s; then the file is written to "
     "/var/spool/upload/failed.",
     [RETRY]),
    ("Do not restart the pump, and do not skip the checksum step.",
     ["Never restart the pump.", "The checksum step must not be skipped."], (1,)),
]

LOST: list[tuple] = [  # the last item is what must be reported
    ("The relay listens on 127.0.0.1:9313.",
     ["The relay listens on 127.0.0.1:9313.", "Marit has the only spare antenna."], (),
     {"Marit has the only spare antenna.": "dropped"}),
    ("The relay listens on 127.0.0.1. Marit has the only spare antenna.",
     ["The relay listens on 127.0.0.1:9313.", "Marit has the only spare antenna."], (),
     {"127.0.0.1:9313": "dropped", "The relay listens on 127.0.0.1:9313.": "dropped"}),
    ("The dashboard refreshes every 30 s and runs on granary.",
     ["The dashboard refreshes every 30 seconds.", "The dashboard runs on granary on port 3000."], (),
     {"3000": "dropped", "The dashboard runs on granary on port 3000.": "dropped"}),
    ("The watering run starts at 03:40.",
     ["The watering run starts at 02:15 on mill.", "The watering run starts at 03:40."], (),
     {"02:15": "dropped", "The watering run starts at 02:15 on mill.": "dropped"}),
    ("The uploader tries 3 times with breaks of 2, 4 and 8 seconds.",
     ["The uploader retries 3 times with pauses of 2, 4 and 8 seconds."], (),
     {"The uploader retries 3 times with pauses of 2": "dropped"}),
    ("The pump restarts at 04:00. The relay listens on port 9313.",
     ["The relay listens on port 9313 and restarts at 04:00."], (), {"and restarts at 04:00.": "dropped"}),
    ("The relay listens on port 9313 for clients.",
     ["The relay listens on port 9313 only for clients."], (),
     {"The relay listens on port 9313 only for clients.": "dropped"}),
    ("The watering run starts at 03:40.",
     ["The watering run starts at 02:15 on mill.",
      "The watering run starts at 03:40.",
      "The run logs to /var/log/irrigation/run.log."], (0,),
     {"/var/log/irrigation/run.log": "dropped", "The run logs to /var/log/irrigation/run.log.": "dropped"}),
    ("Telemetry is on by default and password logins are disabled on barn.",
     ["Telemetry is off by default.", "Password logins are disabled on barn."], (),
     {"Telemetry is on by default": "contradicts"}),
    ("Restart irrigationd after an edit.",
     ["Restart irrigationd after an edit of zones.toml.", "Use --check first."], (),
     {"zones.toml": "dropped", "after an edit of zones.toml.": "dropped", "--check": "dropped",
      "Use --check first.": "dropped"}),
    ("The rack draws 640 W.", ["The rack draws 640 W.", "Nobody may move the rack while the lamps are drying."], (),
     {"Nobody may move the rack": "dropped", "while the lamps are drying.": "dropped"}),
]
