//+------------------------------------------------------------------+
//| GexWallCVD.mq5                                                    |
//| GEX walls (from gex_walls.csv, BOVA11 R$) scaled to WIN + session  |
//| from aggressor-flagged ticks, with wall-defense classification.   |
//|                                                                   |
//| Put wall (long side)  : CVD dn & price holds  -> ABSORB_LONG  (A) |
//|                         CVD dn & price falls  -> NO_DEFENSE       |
//|                         CVD up & price stuck  -> TRAP (stay out)  |
//|                         CVD up & price up     -> BOUNCE           |
//| Call wall (short side): mirror image.                             |
//+------------------------------------------------------------------+
#property copyright "Luiz"
#property version   "1.00"
#property indicator_separate_window
#property indicator_buffers 2
#property indicator_plots   1
#property indicator_label1  "Session CVD"
#property indicator_type1   DRAW_LINE
#property indicator_color1  clrDodgerBlue
#property indicator_width1  2

input string InpWallsFile = "gex_walls.csv"; // written by daily_bova11_gex_report.py
input bool   InpUseCommon = true;          // file in Terminal\Common\Files
input string InpEtfSymbol = "BOVA11";      // used to scale BOVA11 levels to WIN
input double InpManualK   = 0.0;           // WIN pts per BOVA11 R$ (0 = auto WIN/BOVA11 live)
input double InpBandPct   = 0.15;          // wall zone half-width, % of price
input int    InpLookback  = 6;             // bars for CVD / price slope
input double InpStuckATR  = 0.35;          // price "stuck" if |move| < x * ATR(14)
input double InpCvdMult   = 1.0;           // CVD "strong" if |dCVD| >= x * mean|bar delta| * sqrt(N)
input int    InpMaxBars   = 288;           // bars of tick history to compute (~3 sessions M5)
input bool   InpAlerts    = false;         // alert on ABSORB setups (closed bar)
input bool   InpLogStates = true;          // log each classified closed bar to a CSV
input string InpLogFile   = "gex_cvd_states.csv"; // in Terminal\Common\Files

#define ST_NONE        0
#define ST_ABSORB_LONG 1
#define ST_NO_DEF_DN   2
#define ST_TRAP_LONG   3
#define ST_BOUNCE      4
#define ST_ABSORB_SHRT 5
#define ST_NO_DEF_UP   6
#define ST_TRAP_SHRT   7
#define ST_REJECT      8

#define PFX "gcw_"

double cvd[];
double dlt[];

double   g_call = 0, g_put = 0, g_flip = 0, g_oic = 0, g_oip = 0;   // BOVA11 R$
datetime g_wallsDate = 0;
string   g_wallsExpiry = "";   // option expiry the walls describe, for the drift join
// Nearest significant strikes either side of spot. Under OI weighting the
// max-GEX walls sit several percent out, far beyond any sane proximity band,
// so these are the levels price actually trades into during a session.
double   g_zoneCall = 0, g_zonePut = 0;
bool     g_loaded = false;
double   g_k = 0;
uint     g_lastMs = 0;

//+------------------------------------------------------------------+
string StateName(const int s)
{
   switch(s)
   {
      case ST_ABSORB_LONG: return "ABSORB LONG (A)";
      case ST_NO_DEF_DN:   return "NO DEFENSE - dont catch";
      case ST_TRAP_LONG:   return "TRAP - buyers absorbed";
      case ST_BOUNCE:      return "BOUNCE (buyers win)";
      case ST_ABSORB_SHRT: return "ABSORB SHORT (A)";
      case ST_NO_DEF_UP:   return "NO DEFENSE - breakout";
      case ST_TRAP_SHRT:   return "TRAP - sellers absorbed";
      case ST_REJECT:      return "REJECTION (sellers win)";
   }
   return "-";
}

//+------------------------------------------------------------------+
bool LoadWalls()
{
   int fl = FILE_READ | FILE_CSV | FILE_ANSI;
   if(InpUseCommon) fl |= FILE_COMMON;
   int h = FileOpen(InpWallsFile, fl, ';');
   if(h == INVALID_HANDLE)
   {
      PrintFormat("GexWallCVD: cannot open %s (err %d)", InpWallsFile, GetLastError());
      return false;
   }
   double call = 0, put = 0, flip = 0, oic = 0, oip = 0;
   datetime dt = 0;
   string expiry = "";
   double zcall = 0, zput = 0;
   while(!FileIsEnding(h))
   {
      string key = FileReadString(h);
      if(FileIsEnding(h) && key == "") break;
      string val = FileReadString(h);
      StringTrimLeft(key);  StringTrimRight(key);
      StringTrimLeft(val);  StringTrimRight(val);
      if(key == "call_wall")      call = StringToDouble(val);
      else if(key == "put_wall")  put  = StringToDouble(val);
      else if(key == "flip")      flip = StringToDouble(val);
      else if(key == "oi_call")   oic  = StringToDouble(val);
      else if(key == "oi_put")    oip  = StringToDouble(val);
      else if(key == "date")      dt   = StringToTime(val);
      else if(key == "expiry")    expiry = val;
      else if(key == "zone_call") zcall = StringToDouble(val);
      else if(key == "zone_put")  zput  = StringToDouble(val);
   }
   FileClose(h);
   if(call <= 0 || put <= 0) return false;
   g_call = call; g_put = put; g_flip = flip; g_oic = oic; g_oip = oip; g_wallsDate = dt;
   g_wallsExpiry = expiry;
   g_zoneCall = zcall; g_zonePut = zput;
   return true;
}

//+------------------------------------------------------------------+
double GetK()
{
   if(InpManualK > 0) return InpManualK;
   double w = SymbolInfoDouble(_Symbol, SYMBOL_LAST);
   double e = SymbolInfoDouble(InpEtfSymbol, SYMBOL_LAST);
   if(w <= 0) w = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   if(e <= 0) e = SymbolInfoDouble(InpEtfSymbol, SYMBOL_BID);
   if(w > 0 && e > 0) return w / e;
   return g_k;   // keep last known
}

//+------------------------------------------------------------------+
void PutLine(const string name, const double price, const color clr, const ENUM_LINE_STYLE st, const int w)
{
   if(price <= 0) { ObjectDelete(0, name); return; }
   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_HLINE, 0, 0, price);
   ObjectSetDouble(0, name, OBJPROP_PRICE, price);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_STYLE, st);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, w);
   ObjectSetInteger(0, name, OBJPROP_BACK, true);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
}

void PutText(const string name, const datetime t, const double price, const string txt, const color clr)
{
   if(price <= 0) { ObjectDelete(0, name); return; }
   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_TEXT, 0, t, price);
   ObjectMove(0, name, 0, t, price);
   ObjectSetString(0, name, OBJPROP_TEXT, txt);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_FONTSIZE, 8);
   ObjectSetInteger(0, name, OBJPROP_ANCHOR, ANCHOR_LEFT_LOWER);
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
}

void DrawWalls(const datetime tlast)
{
   if(!g_loaded || g_k <= 0) return;
   double c = g_call * g_k, p = g_put * g_k;
   PutLine(PFX + "call", c, clrDodgerBlue, STYLE_SOLID, 2);
   PutLine(PFX + "put",  p, clrOrangeRed,  STYLE_SOLID, 2);
   PutLine(PFX + "flip", g_flip * g_k, clrGray, STYLE_DASH, 1);
   PutLine(PFX + "zc", g_zoneCall * g_k, clrTeal,   STYLE_DASHDOT, 1);
   PutLine(PFX + "zp", g_zonePut  * g_k, clrMaroon, STYLE_DASHDOT, 1);
   PutLine(PFX + "oic",  g_oic * g_k, clrDodgerBlue, STYLE_DOT, 1);
   PutLine(PFX + "oip",  g_oip * g_k, clrOrangeRed,  STYLE_DOT, 1);
   PutText(PFX + "t_call", tlast, c, StringFormat("Call wall %.0f", c), clrDodgerBlue);
   PutText(PFX + "t_put",  tlast, p, StringFormat("Put wall %.0f", p),  clrOrangeRed);
   if(g_flip > 0) PutText(PFX + "t_flip", tlast, g_flip * g_k, StringFormat("flip %.0f", g_flip * g_k), clrGray);
   if(g_oic > 0)  PutText(PFX + "t_oic",  tlast, g_oic * g_k,  StringFormat("OI call %.0f", g_oic * g_k), clrDodgerBlue);
   if(g_oip > 0)  PutText(PFX + "t_oip",  tlast, g_oip * g_k,  StringFormat("OI put %.0f", g_oip * g_k), clrOrangeRed);
}

//+------------------------------------------------------------------+
//| signed aggressor volume for bar [t0, t1)                          |
//+------------------------------------------------------------------+
double BarDelta(const datetime t0, const datetime t1)
{
   MqlTick tk[];
   int n = CopyTicksRange(_Symbol, tk, COPY_TICKS_TRADE, (ulong)t0 * 1000, (ulong)t1 * 1000 - 1);
   if(n <= 0) return 0.0;
   double d = 0.0, prev = tk[0].last;
   int dir = 0;
   for(int k = 0; k < n; k++)
   {
      bool   b = (tk[k].flags & TICK_FLAG_BUY)  != 0;
      bool   s = (tk[k].flags & TICK_FLAG_SELL) != 0;
      double v = (double)tk[k].volume;
      if(b && !s)      d += v;
      else if(s && !b) d -= v;
      else   // no aggressor flag: tick rule fallback
      {
         if(tk[k].last > prev) dir = 1; else if(tk[k].last < prev) dir = -1;
         d += dir * v;
      }
      prev = tk[k].last;
   }
   return d;
}

//+------------------------------------------------------------------+
// Everything EvalBar weighed, kept so the decision can be logged and audited.
struct BarEval
{
   bool   nearPut;
   string level;     // "wall" or "zone"
   double wall;      // the level under test, WIN points
   double dP, dC, thr, sp, atr, band;
};

//+------------------------------------------------------------------+
int EvalBar(const int i, const double &high[], const double &low[], const double &close[],
            BarEval &ev)
{
   ev.nearPut = false; ev.level = "-"; ev.wall = 0;
   ev.dP = 0; ev.dC = 0; ev.thr = 0; ev.sp = 0; ev.atr = 0; ev.band = 0;

   int N = InpLookback;
   if(!g_loaded || g_k <= 0 || i < N + 15) return ST_NONE;

   double band = InpBandPct / 100.0 * close[i];

   // Candidate levels, in WIN points: the two max-GEX walls and the two
   // nearest significant zones. Whichever the bar touches closest wins, so a
   // zone only ever fires when price is genuinely at it.
   double lv[4];   bool   lvPut[4];   string lvName[4];
   lv[0] = g_put  * g_k; lvPut[0] = true;  lvName[0] = "wall";
   lv[1] = g_call * g_k; lvPut[1] = false; lvName[1] = "wall";
   lv[2] = g_zonePut  * g_k; lvPut[2] = true;  lvName[2] = "zone";
   lv[3] = g_zoneCall * g_k; lvPut[3] = false; lvName[3] = "zone";

   int    best = -1;
   double bestDist = 0;
   for(int z = 0; z < 4; z++)
   {
      if(lv[z] <= 0) continue;
      if(low[i] > lv[z] + band || high[i] < lv[z] - band) continue;
      double d = MathAbs(close[i] - lv[z]);
      if(best < 0 || d < bestDist) { best = z; bestDist = d; }
   }
   if(best < 0) return ST_NONE;

   bool nearPut = lvPut[best];
   double put = lv[best], call = lv[best];

   double atr = 0;
   for(int k = i - 13; k <= i; k++)
      atr += MathMax(high[k] - low[k], MathMax(MathAbs(high[k] - close[k-1]), MathAbs(low[k] - close[k-1])));
   atr /= 14.0;

   double dP = close[i] - close[i - N];
   double dC = 0;
   for(int k = i - N + 1; k <= i; k++) dC += dlt[k];

   double m = 0; int cnt = 0;
   for(int k = MathMax(1, i - 49); k <= i; k++) { m += MathAbs(dlt[k]); cnt++; }
   m /= MathMax(cnt, 1);

   double thr = InpCvdMult * m * MathSqrt((double)N);
   double sp  = InpStuckATR * atr;
   bool cUp = (dC >=  thr), cDn = (dC <= -thr);
   bool pUp = (dP >=  sp),  pDn = (dP <= -sp);

   ev.nearPut = nearPut;
   ev.level   = lvName[best];
   ev.wall    = lv[best];
   ev.dP = dP; ev.dC = dC; ev.thr = thr; ev.sp = sp; ev.atr = atr; ev.band = band;

   if(nearPut)
   {
      if(cDn && !pDn) return ST_ABSORB_LONG;
      if(cDn &&  pDn) return ST_NO_DEF_DN;
      if(cUp && !pUp) return ST_TRAP_LONG;
      if(cUp &&  pUp) return ST_BOUNCE;
   }
   else
   {
      if(cUp && !pUp) return ST_ABSORB_SHRT;
      if(cUp &&  pUp) return ST_NO_DEF_UP;
      if(cDn && !pDn) return ST_TRAP_SHRT;
      if(cDn &&  pDn) return ST_REJECT;
   }
   return ST_NONE;
}

//+------------------------------------------------------------------+
void MarkBar(const int st, const datetime t, const double hi, const double lo)
{
   string name = PFX + "m_" + IntegerToString((long)t);
   if(st == ST_NONE) { ObjectDelete(0, name); return; }

   int code; color clr; double price; ENUM_ARROW_ANCHOR anc;
   switch(st)
   {
      case ST_ABSORB_LONG: code = 233; clr = clrLimeGreen; price = lo; anc = ANCHOR_TOP;    break;
      case ST_ABSORB_SHRT: code = 234; clr = clrRed;       price = hi; anc = ANCHOR_BOTTOM; break;
      case ST_TRAP_LONG:   code = 251; clr = clrOrange;    price = lo; anc = ANCHOR_TOP;    break;
      case ST_TRAP_SHRT:   code = 251; clr = clrOrange;    price = hi; anc = ANCHOR_BOTTOM; break;
      case ST_NO_DEF_DN:   code = 251; clr = clrGray;      price = lo; anc = ANCHOR_TOP;    break;
      case ST_NO_DEF_UP:   code = 251; clr = clrGray;      price = hi; anc = ANCHOR_BOTTOM; break;
      case ST_BOUNCE:      code = 159; clr = clrSilver;    price = lo; anc = ANCHOR_TOP;    break;
      default:             code = 159; clr = clrSilver;    price = hi; anc = ANCHOR_BOTTOM; break;
   }
   if(ObjectFind(0, name) < 0)
      ObjectCreate(0, name, OBJ_ARROW, 0, t, price);
   ObjectSetInteger(0, name, OBJPROP_ARROWCODE, code);
   ObjectSetInteger(0, name, OBJPROP_COLOR, clr);
   ObjectSetInteger(0, name, OBJPROP_ANCHOR, anc);
   ObjectSetInteger(0, name, OBJPROP_WIDTH, (st == ST_ABSORB_LONG || st == ST_ABSORB_SHRT) ? 3 : 1);
   ObjectSetString(0, name, OBJPROP_TOOLTIP, StateName(st));
   ObjectSetInteger(0, name, OBJPROP_SELECTABLE, false);
}

//+------------------------------------------------------------------+
// State log. One row per classified closed bar, appended; forward returns are
// joined offline from bar history, so nothing here looks into the future.
//
// Rows are keyed by (time, symbol, period). On a full recalculation MT5 hands
// us the whole visible history again, so g_logFrom -- the newest row already
// in the file for this symbol and period -- stops the log being rewritten.
//+------------------------------------------------------------------+
datetime g_logFrom = 0;
bool     g_logWarned = false;

string LogHeader()
{
   return "time;symbol;period_min;state;state_name;side;wall;flip;close;high;low;"
          "dist;dP;dC;thr;sp;atr;cvd;k;walls_date;walls_expiry;level";
}

// Newest already-logged bar for this symbol/period, so we never duplicate.
// A build that adds a column would otherwise append wider rows under an older
// header, and every reader chokes on the result. Archive instead, so each file
// holds one schema and nothing recorded is lost.
void RollLogIfHeaderChanged()
{
   int fl = FILE_READ | FILE_ANSI;
   if(InpUseCommon) fl |= FILE_COMMON;
   int h = FileOpen(InpLogFile, fl);
   if(h == INVALID_HANDLE) return;            // nothing logged yet
   string first = FileReadString(h);
   FileClose(h);

   if(StringLen(first) == 0) return;
   if(first == LogHeader()) return;           // same columns, keep appending

   // Date AND time, because a second schema change on the same day would
   // otherwise land on the same name, and FILE_REWRITE would discard the
   // earlier archive. Seconds are enough to separate two reloads.
   string stamp = TimeToString(TimeCurrent(), TIME_DATE | TIME_SECONDS);
   StringReplace(stamp, ".", "");
   StringReplace(stamp, ":", "");
   StringReplace(stamp, " ", "-");
   int mv = InpUseCommon ? FILE_COMMON : 0;

   // Still refuse to clobber: if that exact name somehow exists, walk a suffix
   // rather than overwrite something that was never read.
   string archived = InpLogFile + "." + stamp + ".old";
   for(int n = 1; n < 100 && FileIsExist(archived, mv); n++)
      archived = StringFormat("%s.%s-%d.old", InpLogFile, stamp, n);

   if(FileMove(InpLogFile, mv, archived, mv))
      PrintFormat("GexWallCVD: log columns changed; previous log archived as %s",
                  archived);
   else
      PrintFormat("GexWallCVD: log columns changed but archiving failed (err %d) -- "
                  "logging off to avoid ragged rows", GetLastError());
}

//+------------------------------------------------------------------+
datetime LastLoggedBar()
{
   int lf = FILE_READ | FILE_ANSI;
   if(InpUseCommon) lf |= FILE_COMMON;
   int h = FileOpen(InpLogFile, lf);
   if(h == INVALID_HANDLE) return 0;
   datetime newest = 0;
   string want_sym = _Symbol;
   string want_per = IntegerToString(PeriodSeconds() / 60);
   while(!FileIsEnding(h))
   {
      string line = FileReadString(h);
      if(StringLen(line) < 10) continue;
      string f[];
      if(StringSplit(line, ';', f) < 3) continue;
      if(f[1] != want_sym || f[2] != want_per) continue;
      datetime t = StringToTime(f[0]);
      if(t > newest) newest = t;
   }
   FileClose(h);
   return newest;
}

void LogState(const int st, const int i, const datetime t, const BarEval &ev,
              const double &high[], const double &low[], const double &close[])
{
   if(!InpLogStates || st == ST_NONE) return;
   if(t <= g_logFrom) return;

   int lf = FILE_READ | FILE_WRITE | FILE_ANSI;
   if(InpUseCommon) lf |= FILE_COMMON;
   int h = FileOpen(InpLogFile, lf);
   if(h == INVALID_HANDLE)
   {
      if(!g_logWarned)
      {
         PrintFormat("GexWallCVD: cannot open log %s (err %d) -- state logging off",
                     InpLogFile, GetLastError());
         g_logWarned = true;
      }
      return;
   }
   if(FileSize(h) == 0) FileWriteString(h, LogHeader() + "\r\n");
   FileSeek(h, 0, SEEK_END);

   string line = StringFormat(
      "%s;%s;%d;%d;%s;%s;%.1f;%.1f;%.1f;%.1f;%.1f;%.1f;%.1f;%.1f;%.1f;%.1f;%.1f;%.1f;%.4f;%s;%s;%s",
      TimeToString(t, TIME_DATE | TIME_MINUTES | TIME_SECONDS),
      _Symbol, (int)(PeriodSeconds() / 60),
      st, StateName(st), ev.nearPut ? "PUT" : "CALL",
      ev.wall, g_flip * g_k, close[i], high[i], low[i],
      close[i] - ev.wall, ev.dP, ev.dC, ev.thr, ev.sp, ev.atr,
      cvd[i] == EMPTY_VALUE ? 0.0 : cvd[i], g_k,
      TimeToString(g_wallsDate, TIME_DATE),
      g_wallsExpiry == "" ? "-" : g_wallsExpiry,
      ev.level);
   FileWriteString(h, line + "\r\n");
   FileClose(h);
   g_logFrom = t;
}

//+------------------------------------------------------------------+
int OnInit()
{
   SetIndexBuffer(0, cvd, INDICATOR_DATA);
   SetIndexBuffer(1, dlt, INDICATOR_CALCULATIONS);
   PlotIndexSetDouble(0, PLOT_EMPTY_VALUE, EMPTY_VALUE);
   IndicatorSetString(INDICATOR_SHORTNAME, "GEX Wall CVD");
   IndicatorSetInteger(INDICATOR_DIGITS, 0);
   SymbolSelect(InpEtfSymbol, true);
   g_loaded = LoadWalls();
   if(InpLogStates)
   {
      RollLogIfHeaderChanged();
      g_logFrom = LastLoggedBar();
      if(g_logFrom > 0)
         PrintFormat("GexWallCVD: state log resumes after %s",
                     TimeToString(g_logFrom, TIME_DATE | TIME_MINUTES));
   }
   EventSetTimer(30);
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   EventKillTimer();
   ObjectsDeleteAll(0, PFX);
   Comment("");
}

void OnTimer()
{
   bool ok = LoadWalls();
   if(ok) g_loaded = true;
}

//+------------------------------------------------------------------+
int OnCalculate(const int rates_total, const int prev_calculated, const datetime &time[],
                const double &open[], const double &high[], const double &low[], const double &close[],
                const long &tick_volume[], const long &volume[], const int &spread[])
{
   if(rates_total < InpLookback + 20) return(0);
   if(prev_calculated > 0 && prev_calculated == rates_total && GetTickCount() - g_lastMs < 500)
      return(prev_calculated);
   g_lastMs = GetTickCount();
   g_k = GetK();

   int start;
   if(prev_calculated == 0)
   {
      ArrayInitialize(cvd, EMPTY_VALUE);
      ArrayInitialize(dlt, 0.0);
      start = MathMax(1, rates_total - InpMaxBars);
   }
   else start = prev_calculated - 1;

   for(int i = start; i < rates_total; i++)
   {
      datetime t1 = (i < rates_total - 1) ? time[i + 1] : time[i] + PeriodSeconds();
      dlt[i] = BarDelta(time[i], t1);
      MqlDateTime a, b;
      TimeToStruct(time[i], a);
      TimeToStruct(time[i - 1], b);
      double prev = (a.day_of_year != b.day_of_year || cvd[i - 1] == EMPTY_VALUE) ? 0.0 : cvd[i - 1];
      cvd[i] = prev + dlt[i];
   }

   if(g_loaded && g_k > 0)
   {
      DrawWalls(time[rates_total - 1]);
      for(int i = MathMax(start, InpLookback + 15); i < rates_total - 1; i++)
      {
         if(time[i] < g_wallsDate) continue;   // walls only valid from their snapshot date
         BarEval ev;
         int st = EvalBar(i, high, low, close, ev);
         MarkBar(st, time[i], high[i], low[i]);
         LogState(st, i, time[i], ev, high, low, close);
      }
      BarEval evLast;
      int last = (time[rates_total - 2] >= g_wallsDate)
                 ? EvalBar(rates_total - 2, high, low, close, evLast) : ST_NONE;
      Comment(StringFormat("GEX Wall CVD | put %.0f  call %.0f  flip %.0f | zones %.0f / %.0f"
                           " | k=%.1f | last closed bar: %s",
                           g_put * g_k, g_call * g_k, g_flip * g_k,
                           g_zonePut * g_k, g_zoneCall * g_k, g_k, StateName(last)));
      static datetime lastAlert = 0;
      if(InpAlerts && (last == ST_ABSORB_LONG || last == ST_ABSORB_SHRT) && lastAlert != time[rates_total - 2])
      {
         lastAlert = time[rates_total - 2];
         Alert(_Symbol, " ", StateName(last));
      }
   }
   else
      Comment("GEX Wall CVD | walls not loaded (", InpWallsFile, ") or no WIN/", InpEtfSymbol, " price for scaling");

   return(rates_total);
}
//+------------------------------------------------------------------+