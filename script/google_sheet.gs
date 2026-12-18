/**
 * Receives the rows of mbda/journal.py and writes them to this Google Sheet. Paste it once:
 *   1. Google Sheet > Extensions > Apps Script: replace the code with this file, Save.
 *   2. Deploy > New deployment > type "Web app". Execute as: Me. Who has access: Anyone. Deploy, then allow access.
 *   3. Copy the URL that ends in /exec into os.environ["SHEET_URL"] in the notebook.
 * The URL is a secret: whoever has it can write to the sheet (but not read it).
 * Tabs and columns are created by themselves; you may move, colour or hide columns, but keep the names in row 1.
 */
function doPost(e) {
  var lock = LockService.getScriptLock();                      // two trainings send at the same time
  try {
    lock.waitLock(30000);
    var message = JSON.parse(e.postData.contents);
    var cache = CacheService.getScriptCache();
    if (!cache.get(message.id)) {                              // sent again because the first answer got lost
      var book = SpreadsheetApp.getActiveSpreadsheet();
      message.tabs.forEach(function (tab) { write(book, tab); });
      SpreadsheetApp.flush();
      cache.put(message.id, '1', 21600);
    }
    return reply({ ok: true });
  } catch (err) {
    return reply({ ok: false, error: String(err) });
  } finally {
    lock.releaseLock();
  }
}

function reply(answer) {
  return ContentService.createTextOutput(JSON.stringify(answer)).setMimeType(ContentService.MimeType.JSON);
}

function write(book, tab) {
  var sheet = book.getSheetByName(tab.name) || book.insertSheet(tab.name);
  var width = sheet.getLastColumn();
  var head = width ? sheet.getRange(1, 1, 1, width).getValues()[0].map(String) : [];
  tab.rows.forEach(function (row) {
    Object.keys(row).forEach(function (k) { if (head.indexOf(k) < 0) head.push(k); });
  });
  if (head.length > width) {
    if (head.length > sheet.getMaxColumns()) {
      sheet.insertColumnsAfter(sheet.getMaxColumns(), head.length - sheet.getMaxColumns());
    }
    sheet.getRange(1, 1, 1, head.length).setValues([head]).setFontWeight('bold');
    sheet.setFrozenRows(1);
  }

  var last = sheet.getLastRow(), fresh = [];
  if (!tab.key) {
    fresh = tab.rows.map(function (row) { return line(head, row, null); });
  } else {
    var table = last > 1 ? sheet.getRange(2, 1, last - 1, head.length).getValues() : [];
    var at = {}, column = head.indexOf(tab.key), old = table.length, changed = {};
    table.forEach(function (r, i) { at[r[column]] = i; });
    tab.rows.forEach(function (row) {
      var i = at[row[tab.key]];
      if (i === undefined) { i = at[row[tab.key]] = table.length; table.push(line(head, row, null)); }
      else { table[i] = line(head, row, table[i]); }
      if (i < old) changed[i] = true;
    });
    Object.keys(changed).forEach(function (i) {
      sheet.getRange(Number(i) + 2, 1, 1, head.length).setValues([table[i]]);
    });
    fresh = table.slice(old);
  }
  if (fresh.length) {
    var need = last + fresh.length - sheet.getMaxRows();
    if (need > 0) sheet.insertRowsAfter(sheet.getMaxRows(), need);
    sheet.getRange(last + 1, 1, fresh.length, head.length).setValues(fresh);
  }
}

/** One sheet row. Keys that were not sent keep their old value; text is never read as a formula. */
function line(head, row, old) {
  return head.map(function (k, i) {
    var v = k in row ? row[k] : (old ? old[i] : '');
    if (v === null || v === undefined) return '';
    return typeof v === 'string' && /^[=+\-@]/.test(v) ? "'" + v : v;
  });
}
