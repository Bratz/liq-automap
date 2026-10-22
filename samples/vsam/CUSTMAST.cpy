      *================================================================*
      * CUSTMAST   CUSTOMER MASTER RECORD            LEGACY CBS        *
      * RECORD LENGTH 531, FIXED, EBCDIC                               *
      *================================================================*
       01  CUST-MAST-REC.
      *    CUSTOMER INFORMATION FILE NUMBER
           05  CIF-NO                  PIC 9(8).
      *    HOME BRANCH CODE
           05  BR-CD                   PIC 9(4).
      *    CUSTOMER TYPE
           05  CUST-TYP                PIC X(1).
               88  CUST-INDIVIDUAL         VALUE 'I'.
               88  CUST-CORPORATE          VALUE 'C'.
      *    TITLE OR SALUTATION
           05  TTL                     PIC X(4).
      *    FIRST NAME
           05  FST-NM                  PIC X(20).
      *    MIDDLE NAME
           05  MID-NM                  PIC X(20).
      *    LAST NAME (SURNAME)
           05  LST-NM                  PIC X(20).
      *    REGISTERED NAME OF A CORPORATE CUSTOMER
           05  CORP-NM                 PIC X(40).
      *    DATE OF BIRTH OR OF INCORPORATION CCYYMMDD
           05  BIRTH-INC-DT            PIC 9(8).
      *    DATE THE CIF WAS OPENED YYMMDD
           05  CIF-OPN-DT              PIC 9(6).
      *    GENDER
           05  GNDR                    PIC X(1).
               88  GNDR-MALE               VALUE 'M'.
               88  GNDR-FEMALE             VALUE 'F'.
      *    MARITAL STATUS
           05  MRTL-STS                PIC X(1).
               88  MRTL-MARRIED            VALUE 'M'.
               88  MRTL-SINGLE             VALUE 'S'.
               88  MRTL-WIDOWED            VALUE 'W'.
               88  MRTL-DIVORCED           VALUE 'D'.
      *    NATIONALITY
           05  NATNLTY                 PIC X(3).
      *    RESIDENTIAL STATUS
           05  RES-STS                 PIC X(1).
               88  RES-RESIDENT            VALUE 'R'.
               88  RES-NON-RESIDENT        VALUE 'N'.
      *    OCCUPATION
           05  OCCPN                   PIC X(20).
      *    STAFF FLAG
           05  STF-FLG                 PIC X(1).
      *    BLACKLISTED FLAG
           05  BLK-LST-FLG             PIC X(1).
      *    PREFERRED LANGUAGE OF CORRESPONDENCE
           05  PREF-LANG               PIC X(1).
               88  LANG-ENGLISH            VALUE 'E'.
               88  LANG-HINDI              VALUE 'H'.
               88  LANG-MARATHI            VALUE 'M'.
      *    CUSTOMER SEGMENT
           05  SEG-CD                  PIC X(4).
      *    ADDRESSES: 1 = PRIMARY, 2 = SECONDARY
           05  ADR OCCURS 2 TIMES.
      *        ADDRESS TYPE
               10  ADR-TYP             PIC X(1).
                   88  ADR-HOME            VALUE 'H'.
                   88  ADR-OFFICE          VALUE 'O'.
                   88  ADR-WORK            VALUE 'W'.
                   88  ADR-REGISTERED      VALUE 'R'.
                   88  ADR-FACTORY         VALUE 'F'.
      *        ADDRESS LINE 1
               10  ADR-LN1             PIC X(30).
      *        ADDRESS LINE 2
               10  ADR-LN2             PIC X(30).
      *        CITY
               10  ADR-CITY            PIC X(20).
      *        STATE CODE
               10  ADR-STE             PIC X(2).
      *        PIN CODE (POSTAL CODE)
               10  ADR-PIN             PIC X(6).
      *        COUNTRY CODE
               10  ADR-CTRY            PIC X(2).
      *    MOBILE NUMBER
           05  MOB-NO                  PIC X(10).
      *    LANDLINE NUMBER
           05  LAND-NO                 PIC X(11).
      *    EMAIL ADDRESS
           05  EMAIL-ID                PIC X(40).
      *    IDENTITY DOCUMENTS
           05  ID OCCURS 2 TIMES.
      *        ID DOCUMENT TYPE
               10  ID-TYP              PIC X(4).
      *        ID DOCUMENT NUMBER
               10  ID-NO               PIC X(25).
      *        ID ISSUE DATE CCYYMMDD
               10  ID-ISS-DT           PIC X(8).
      *        ID EXPIRY DATE CCYYMMDD
               10  ID-EXP-DT           PIC X(8).
      *    KYC STATUS
           05  KYC-STS                 PIC X(1).
               88  KYC-COMPLETE            VALUE 'C'.
               88  KYC-PENDING             VALUE 'P'.
           05  FILLER                  PIC X(20).
      *    DATE OF LAST MAINTENANCE CCYYMMDD
           05  LST-MNT-DT              PIC 9(8) COMP-3.
      *    USER WHO LAST MAINTAINED THE RECORD
           05  LST-MNT-USR             PIC X(8).
