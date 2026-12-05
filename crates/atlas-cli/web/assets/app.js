'use strict';
// Atlas workspace UI.
//
// The panel list is not written here: it comes from the `web` component
// (web.panels). This file only renders what the declaration and the sources
// say. A missing reading is shown as a dash with its reason, never as 0.

(function () {
  var panelsEl = document.getElementById('panels');
  var statusEl = document.getElementById('status');
  var refreshEl = document.getElementById('refresh');

  var DASH = '—';
  var LABELS = {
    ok: 'ok',
    undetermined: 'undetermined',
    needs_backend: 'needs_backend',
    missing: 'missing',
    error: 'error',
    budget_exhausted: 'budget_exhausted',
    not_executed: '未执行',
    unverified: '未验证'
  };

  function el(tag, className, content) {
    var node = document.createElement(tag);
    if (className) { node.className = className; }
    if (content !== undefined && content !== null) { node.textContent = String(content); }
    return node;
  }

  // A value the source did not provide is a dash, not a zero.
  function cell(value) {
    var td = el('td');
    if (value === undefined || value === null || value === '') {
      td.appendChild(el('span', 'missing', DASH));
    } else {
      td.appendChild(el('span', 'value', value));
    }
    return td;
  }

  function badge(status) {
    var word = status === undefined || status === null || status === '' ? 'unknown' : String(status);
    var label = LABELS[word] || word;
    return el('span', 'badge badge-' + word, label);
  }

  function levelTag(level) {
    return el('span', 'level', '[' + (level || 'unknown') + ']');
  }

  // The level of a reading comes from the panel declaration, never from here.
  function fieldLevel(panel, name) {
    var fields = panel.fields || [];
    for (var i = 0; i < fields.length; i += 1) {
      if (fields[i].name === name) { return fields[i].level || 'unknown'; }
    }
    return 'unknown';
  }

  function table(headers) {
    var node = el('table', 'grid');
    var head = el('thead');
    var row = el('tr');
    headers.forEach(function (title) { row.appendChild(el('th', null, title)); });
    head.appendChild(row);
    node.appendChild(head);
    node.appendChild(el('tbody'));
    return node;
  }

  function bodyOf(node) { return node.querySelector('tbody'); }

  function fetchJson(source) {
    var options = { headers: { 'Accept': 'application/json' }, cache: 'no-store' };
    if (source.method === 'POST') {
      options.method = 'POST';
      options.headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(source.body || {});
    }
    return fetch(source.path, options).then(function (response) {
      return response.text().then(function (raw) {
        var data = null;
        try { data = raw ? JSON.parse(raw) : null; } catch (error) { data = null; }
        if (!response.ok) {
          return {
            ok: false,
            status: response.status,
            data: data,
            error: 'HTTP ' + response.status + (raw ? '：' + raw.slice(0, 200) : '')
          };
        }
        return { ok: true, status: response.status, data: data, error: null };
      });
    }).catch(function (error) {
      return {
        ok: false,
        status: 0,
        data: null,
        error: '请求失败：' + String(error && error.message ? error.message : error)
      };
    });
  }

  function renderCapabilityMap(panel, body, results) {
    var payload = results[0] ? results[0].data : null;
    var components = payload && payload.components ? payload.components : [];
    if (!components.length) {
      body.appendChild(el('p', 'empty', panel.empty_state || '没有可声明的能力。'));
      return;
    }
    if (payload && payload.authority) {
      body.appendChild(el('p', 'meta', '目录权威：' + payload.authority));
    }
    components.forEach(function (component) {
      var block = el('article', 'block');
      block.appendChild(el('h3', null, component.id));
      var operations = component.operations || [];
      block.appendChild(el('p', 'meta', '操作 ' + operations.length + ' 个'));
      var list = el('ul', 'ops');
      operations.forEach(function (operation) {
        var item = el('li');
        item.appendChild(el('span', 'op-id', operation.id));
        item.appendChild(badge(operation.availability));
        var inputs = (operation.inputs || []).map(function (port) { return port.name; }).join('、');
        var output = operation.output ? operation.output.name : null;
        item.appendChild(el('span', 'meta',
          '输入：' + (inputs || DASH) + '；输出：' + (output || DASH)));
        list.appendChild(item);
      });
      block.appendChild(list);
      var nonAuthorities = el('ul', 'non-authorities');
      (component.non_authorities || []).forEach(function (item) {
        nonAuthorities.appendChild(el('li', null, '不是权威：' + item));
      });
      block.appendChild(nonAuthorities);
      body.appendChild(block);
    });
  }

  function renderTasks(panel, body, results) {
    var tasks = results[0] ? results[0].data : null;
    if (!Array.isArray(tasks) || !tasks.length) {
      body.appendChild(el('p', 'empty', panel.empty_state || '没有任务。'));
      return;
    }
    var grid = table(['任务', '目标', '状态', '预算', '步骤', '备注']);
    var rows = bodyOf(grid);
    tasks.forEach(function (task) {
      var row = el('tr');
      row.appendChild(cell(task.id));
      row.appendChild(cell(task.goal));
      var status = el('td');
      status.appendChild(badge(task.status));
      row.appendChild(status);
      row.appendChild(cell(task.used === undefined || task.used === null
        ? null
        : String(task.used) + ' / ' + String(task.budget)));
      row.appendChild(cell(task.steps === undefined || task.steps === null ? null : String(task.steps)));
      row.appendChild(cell(task.legacy_unverified_note || null));
      rows.appendChild(row);
    });
    body.appendChild(grid);
    tasks.forEach(function (task) { renderTaskDetail(panel, body, task); });
  }

  // The steps and attempts of one task. A task record that cannot be read is
  // shown as a gap in this row; the rest of the panel stays readable.
  function renderTaskDetail(panel, body, task) {
    var block = el('article', 'block');
    block.appendChild(el('h3', null, '步骤与 attempt：' + task.id));
    var note = el('p', 'pending', '读取步骤明细…');
    block.appendChild(note);
    body.appendChild(block);
    fetchJson({
      kind: 'http',
      method: 'GET',
      path: '/api/task?id=' + encodeURIComponent(task.id)
    }).then(function (result) {
      note.textContent = '';
      if (!result.ok) {
        note.appendChild(el('p', 'panel-error',
          '步骤明细不可读（source=host, status=error）：' + result.error));
        return;
      }
      var view = result.data || {};
      var steps = view.steps || [];
      if (!steps.length) {
        note.appendChild(el('p', 'empty', '这个任务没有步骤。'));
        return;
      }
      var grid = table(['步骤', '状态', '动作', '读数', '说明']);
      var rows = bodyOf(grid);
      steps.forEach(function (step) {
        var attempts = step.attempts || [];
        var attempt = attempts.length ? attempts[attempts.length - 1] : null;
        var line = el('tr');
        line.appendChild(cell(step.id));
        var status = el('td');
        status.appendChild(badge(attempt ? attempt.status : null));
        line.appendChild(status);
        var action = attempt && attempt.request && attempt.request.action
          ? attempt.request.action.kind
          : null;
        line.appendChild(cell(action));
        var reading = el('td');
        if (!attempt) {
          reading.appendChild(el('span', 'missing', DASH));
          reading.appendChild(el('div', 'meta', '这一步还没有执行过'));
        } else if (!attempt.has_output) {
          reading.appendChild(el('span', 'missing', '未执行'));
          reading.appendChild(levelTag(fieldLevel(panel, 'reading')));
          reading.appendChild(el('div', 'meta', '没有产物：不得当作读数'));
        } else {
          reading.appendChild(el('span', 'missing', DASH));
          reading.appendChild(levelTag(fieldLevel(panel, 'reading')));
          reading.appendChild(el('div', 'meta',
            '产物在 /api/result/<n>?id=；缺参照时按 undetermined 读，不折成 0'));
        }
        line.appendChild(reading);
        var explain = el('td');
        if (attempt && attempt.worker_status) {
          explain.appendChild(el('div', null, 'worker 收尾状态：' + attempt.worker_status));
        }
        if (attempt && attempt.error) {
          explain.appendChild(el('div', null, attempt.error));
        }
        var issues = attempt && attempt.issues ? attempt.issues : [];
        issues.forEach(function (issue) {
          explain.appendChild(el('div', null, issue.message + '（' + issue.unlock + '）'));
        });
        line.appendChild(explain);
        rows.appendChild(line);
      });
      block.appendChild(grid);
    });
  }

  function renderTimeline(panel, body, results) {
    var batch = results[0] ? results[0].data : null;
    if (!batch) {
      body.appendChild(el('p', 'empty', panel.empty_state || '还没有动态帧。'));
      return;
    }
    if (batch.recording_error) {
      body.appendChild(el('p', 'panel-error', '记录失败（status=error）：' + batch.recording_error));
    }
    if (batch.lost) {
      body.appendChild(el('p', 'panel-error',
        '缺口（status=missing）：请求的前驱已经不在事件缓冲区里，丢失的帧不会被补齐。'));
    }
    var events = batch.events || [];
    if (!events.length) {
      body.appendChild(el('p', 'empty', panel.empty_state || '还没有动态帧。'));
      return;
    }
    var layerLevel = fieldLevel(panel, 'layers');
    var nllLevel = fieldLevel(panel, 'reference_nll_nats');
    var grid = table(['#', '时间', '动作', '模型', '会话', '读数']);
    var rows = bodyOf(grid);
    events.forEach(function (frame) {
      var row = el('tr');
      row.appendChild(cell(frame.seq));
      row.appendChild(cell(frame.time_ms));
      row.appendChild(cell(frame.action));
      row.appendChild(cell(frame.model));
      row.appendChild(cell(frame.session));
      var readings = el('td');
      var layers = frame.layers || [];
      if (layers.length) {
        layers.forEach(function (layer) {
          var line = el('div');
          line.appendChild(el('span', 'value', layer.name + ' = ' + layer.rms));
          line.appendChild(levelTag(layerLevel));
          readings.appendChild(line);
        });
      } else if (frame.layer_note) {
        readings.appendChild(el('span', 'missing', DASH));
        readings.appendChild(el('div', 'meta', frame.layer_note));
      } else {
        readings.appendChild(el('span', 'missing', DASH));
        readings.appendChild(el('div', 'meta', '这一帧没有层观测'));
      }
      if (frame.reference_nll_nats === undefined || frame.reference_nll_nats === null) {
        readings.appendChild(el('div', 'meta', 'reference_nll_nats：' + DASH + '（来源没给）'));
      } else {
        var nll = el('div');
        nll.appendChild(el('span', 'value', 'reference_nll_nats = ' + frame.reference_nll_nats));
        nll.appendChild(levelTag(nllLevel));
        nll.appendChild(el('span', 'level', '（没有参照，不是结论）'));
        readings.appendChild(nll);
      }
      row.appendChild(readings);
      rows.appendChild(row);
    });
    body.appendChild(grid);
  }

  function renderNarration(panel, body, results) {
    var batch = results[0] ? results[0].data : null;
    var events = batch && batch.events ? batch.events : [];
    var cards = [];
    events.forEach(function (frame) {
      if (frame.narration) { cards.push(frame.narration); }
    });
    if (!cards.length) {
      body.appendChild(el('p', 'empty', panel.empty_state || '还没有转述卡。'));
      return;
    }
    cards.forEach(function (card) {
      var block = el('article', 'card');
      var title = el('h4');
      title.appendChild(el('span', null, card.title));
      block.appendChild(title);
      var line = el('p', 'meta');
      line.appendChild(badge(card.status));
      line.appendChild(el('span', null, ' '));
      line.appendChild(badge(card.verified ? 'ok' : 'unverified'));
      line.appendChild(el('span', null, ' 精度：' + (card.precision || DASH)));
      block.appendChild(line);
      block.appendChild(el('p', null, card.body));
      var digest = el('p', 'digest');
      if (card.verified) {
        digest.appendChild(el('span', null, 'evidence_digest: ' + (card.evidence_digest || DASH)));
      } else {
        digest.appendChild(el('span', 'missing', '未验证：' + DASH + '（宿主没有核对到证据字节）'));
      }
      block.appendChild(digest);
      if (card.verification) {
        block.appendChild(el('p', 'meta', '核对方式：' + card.verification));
      }
      if (card.next) {
        block.appendChild(el('p', 'meta', '下一步：' + card.next));
      }
      body.appendChild(block);
    });
  }

  function renderGaps(panel, body, results) {
    var rows = results[0] ? results[0].data : null;
    if (!Array.isArray(rows) || !rows.length) {
      body.appendChild(el('p', 'empty', panel.empty_state || '没有缺口行。'));
      return;
    }
    var grid = table(['来源', '对象', '状态', '原因', '下一步', '路线', '证据']);
    var tbody = bodyOf(grid);
    rows.forEach(function (row) {
      var line = el('tr');
      line.appendChild(cell(row.source));
      line.appendChild(cell(row.subject));
      var status = el('td');
      status.appendChild(badge(row.status));
      line.appendChild(status);
      line.appendChild(cell(row.reason));
      line.appendChild(cell(row.next_edge));
      line.appendChild(cell(row.route));
      line.appendChild(cell(row.evidence_ref));
      tbody.appendChild(line);
    });
    body.appendChild(grid);
  }

  function renderHandcalc(panel, body, results) {
    var loops = results[0] ? results[0].data : null;
    if (!Array.isArray(loops) || !loops.length) {
      body.appendChild(el('p', 'empty', panel.empty_state || '没有手算 loop。'));
      return;
    }
    var grid = table(['loop', '命题', '状态', '预算', '下一条边']);
    var tbody = bodyOf(grid);
    loops.forEach(function (loop) {
      var line = el('tr');
      line.appendChild(cell(loop.id));
      line.appendChild(cell(loop.claim));
      var status = el('td');
      status.appendChild(badge(loop.status));
      line.appendChild(status);
      var budget = loop.budget || {};
      line.appendChild(cell(budget.used_steps === undefined
        ? null
        : String(budget.used_steps) + ' / ' + String(budget.max_steps) + ' 步'));
      var edge = loop.next_edge;
      var edgeCell = el('td');
      if (edge) {
        edgeCell.appendChild(el('span', 'value', edge.kind + '：' + edge.key));
        if (edge.instruction) { edgeCell.appendChild(el('div', 'meta', edge.instruction)); }
        if (edge.blocked_by) { edgeCell.appendChild(el('div', 'meta', '被阻塞：' + edge.blocked_by)); }
        if (edge.atlas_route) { edgeCell.appendChild(el('div', 'meta', '路线：' + edge.atlas_route)); }
      } else {
        edgeCell.appendChild(el('span', 'missing', DASH));
        edgeCell.appendChild(el('div', 'meta', '没有待补的边（这只是局部闭合，不是对命题为真的判断）'));
      }
      line.appendChild(edgeCell);
      tbody.appendChild(line);
    });
    body.appendChild(grid);
  }

  // The launch surface: one row per tool the host publishes. Fields come only
  // from the published inputSchema; a shape this form cannot carry is named
  // and left alone instead of being guessed.

  var SCALAR_CONTROLS = {
    string: 'text',
    integer: 'integer',
    number: 'number',
    boolean: 'boolean'
  };

  // The shape of one published property: a scalar with a control, or the
  // shape itself so the row can say where the call has to come from.
  function classifyProperty(property) {
    if (property === true) { return { shape: '布尔 schema true（任意 JSON）' }; }
    if (property === false) { return { shape: '布尔 schema false' }; }
    if (!property || typeof property !== 'object') { return { shape: '没有类型声明' }; }
    if (property.$ref) { return { shape: '$ref ' + String(property.$ref) }; }
    if (property.allOf) { return { shape: 'allOf' }; }
    if (property.anyOf) { return { shape: 'anyOf（联合）' }; }
    if (property.oneOf) { return { shape: 'oneOf（联合）' }; }
    var choices = property.enum;
    if (Array.isArray(choices) && choices.length) {
      var scalars = choices.every(function (item) {
        return typeof item === 'string' || typeof item === 'number' || typeof item === 'boolean';
      });
      if (!scalars) { return { shape: 'enum 含非标量值' }; }
      return { shape: 'enum', control: 'enum', choices: choices };
    }
    var type = property.type;
    if (type === 'object') { return { shape: 'object（对象）' }; }
    if (type === 'array') { return { shape: 'array（数组）' }; }
    if (typeof type === 'string' && SCALAR_CONTROLS[type]) {
      return { shape: type, control: SCALAR_CONTROLS[type] };
    }
    if (Array.isArray(type)) {
      var others = type.filter(function (item) { return item !== 'null'; });
      if (others.length === 1 && SCALAR_CONTROLS[others[0]]) {
        return { shape: others[0] + ' | null', control: SCALAR_CONTROLS[others[0]] };
      }
      return { shape: 'type 联合：' + type.join(' | ') };
    }
    return { shape: '没有 type 也没有 enum' };
  }

  function propertyNote(property, info) {
    var parts = [];
    if (property && typeof property === 'object') {
      if (typeof property.description === 'string' && property.description) {
        parts.push(property.description);
      }
      if (property.minimum !== undefined) { parts.push('minimum ' + property.minimum); }
      if (property.maximum !== undefined) { parts.push('maximum ' + property.maximum); }
      if (typeof property.format === 'string') { parts.push('format ' + property.format); }
      if (property.default !== undefined) { parts.push('default ' + JSON.stringify(property.default)); }
    }
    parts.push('形状：' + info.shape);
    return parts.join('；');
  }

  function actionField(name, property, required) {
    var info = classifyProperty(property);
    var wrap = el('div', 'field');
    var label = el('label', 'field-label');
    label.appendChild(el('span', 'field-name', name));
    label.appendChild(el('span', required ? 'field-required' : 'field-optional', required ? '必填' : '可选'));
    wrap.appendChild(label);
    var control = null;
    if (info.control === 'enum') {
      control = el('select', 'field-input');
      control.appendChild(el('option', null, '（不发送这个键）'));
      info.choices.forEach(function (choice) {
        control.appendChild(el('option', null, String(choice)));
      });
    } else if (info.control === 'boolean') {
      control = el('select', 'field-input');
      control.appendChild(el('option', null, '（不发送这个键）'));
      control.appendChild(el('option', null, 'true'));
      control.appendChild(el('option', null, 'false'));
    } else if (info.control) {
      control = el('input', 'field-input');
      control.type = 'text';
      control.value = '';
      control.autocomplete = 'off';
      if (info.control === 'integer') { control.setAttribute('inputmode', 'numeric'); }
      if (info.control === 'number') { control.setAttribute('inputmode', 'decimal'); }
    }
    if (control) {
      control.setAttribute('name', name);
      wrap.appendChild(control);
    }
    wrap.appendChild(el('p', 'field-note', propertyNote(property, info)));
    var error = el('p', 'field-error');
    wrap.appendChild(error);
    return { node: wrap, name: name, required: !!required, info: info, control: control, error: error };
  }

  // The arguments one row carries: only filled fields become keys.
  function readArguments(fields) {
    var args = {};
    var complete = true;
    fields.forEach(function (field) {
      field.error.textContent = '';
      var control = field.control;
      if (!control) { return; }
      if (control.tagName === 'SELECT') {
        var index = control.selectedIndex;
        if (index <= 0) {
          if (field.required) {
            complete = false;
            field.error.textContent = '必填字段：从下拉里选一个值。';
          }
          return;
        }
        if (field.info.control === 'boolean') {
          args[field.name] = control.value === 'true';
        } else {
          args[field.name] = field.info.choices[index - 1];
        }
        return;
      }
      var text = String(control.value === undefined || control.value === null ? '' : control.value).trim();
      if (text === '') {
        if (field.required) {
          complete = false;
          field.error.textContent = '必填字段：需要填写这个字段。';
        }
        return;
      }
      if (field.info.control === 'integer') {
        var integer = Number(text);
        if (!isFinite(integer) || Math.floor(integer) !== integer) {
          complete = false;
          field.error.textContent = '需要十进制整数。';
          return;
        }
        args[field.name] = integer;
        return;
      }
      if (field.info.control === 'number') {
        var decimal = Number(text);
        if (!isFinite(decimal)) {
          complete = false;
          field.error.textContent = '需要有限数。';
          return;
        }
        args[field.name] = decimal;
        return;
      }
      args[field.name] = text;
    });
    return complete ? args : null;
  }

  function byteLength(text) {
    try { return new TextEncoder().encode(text).length; } catch (error) { return text.length; }
  }

  function parsePayload(raw) {
    if (!raw) { return null; }
    try { return JSON.parse(raw); } catch (error) { return null; }
  }

  // A status badge only when the body carries a status word of its own.
  function statusWord(payload) {
    if (payload && typeof payload === 'object' && !Array.isArray(payload)
      && typeof payload.status === 'string') {
      return payload.status;
    }
    return null;
  }

  function nextStep(status) {
    if (status === 0) { return '确认宿主仍在运行、页面与宿主同源；请求没有到达宿主。'; }
    if (status === 403) { return '确认页面与宿主同源（同一 http://127.0.0.1 端口下的 /ui）后重试。'; }
    if (status === 400) { return '按原因点名的字段改参数后重发；宿主已拒绝，未执行。'; }
    if (status === 415) { return '请求头必须是 application/json（本面板固定发送）。'; }
    if (status === 405 || status === 404) { return '检查路径与方法。'; }
    return '确认宿主仍在运行。';
  }

  function showActionResult(resultEl, action, outcome) {
    resultEl.textContent = '';
    var head = el('p', 'result-head');
    var facts = ' · ' + outcome.bytes + ' B · ' + outcome.elapsed + ' ms';
    if (outcome.status === 0) {
      head.appendChild(el('strong', null, '请求未到达宿主'));
    } else if (outcome.ok) {
      head.appendChild(el('strong', null, '宿主已返回：HTTP ' + outcome.status));
      head.appendChild(el('span', null, facts));
    } else {
      head.appendChild(el('strong', null, '宿主拒绝：HTTP ' + outcome.status));
      head.appendChild(el('span', null, facts));
    }
    head.appendChild(el('span', 'meta', '（传输事实：POST /api/tool name=' + action.tool + '）'));
    resultEl.appendChild(head);
    if (outcome.ok) {
      var word = statusWord(outcome.data);
      if (word) { resultEl.appendChild(badge(word)); }
      var payload = el('pre', 'payload');
      payload.textContent = outcome.raw;
      resultEl.appendChild(payload);
      return;
    }
    var grid = table(['来源', '对象', '状态', '原因', '下一步', '路线', '证据']);
    var row = el('tr');
    row.appendChild(cell('host'));
    row.appendChild(cell('POST /api/tool name=' + action.tool));
    var statusCell = el('td');
    statusCell.appendChild(badge('error'));
    row.appendChild(statusCell);
    var reason = outcome.status === 0
      ? '请求未到达宿主：' + String(outcome.error || '')
      : 'HTTP ' + outcome.status + '：' + String(outcome.raw || outcome.error || '');
    row.appendChild(cell(reason));
    row.appendChild(cell(nextStep(outcome.status)));
    row.appendChild(cell(action.route));
    row.appendChild(cell(null));
    bodyOf(grid).appendChild(row);
    resultEl.appendChild(grid);
  }

  function flightControl() {
    var control = {
      active: false,
      buttons: [],
      register: function (button) { control.buttons.push(button); },
      start: function () {
        control.active = true;
        control.buttons.forEach(function (button) { button.disabled = true; });
      },
      finish: function () {
        control.active = false;
        control.buttons.forEach(function (button) { button.disabled = false; });
      }
    };
    return control;
  }

  function runAction(action, fields, stateEl, resultEl, flight) {
    if (flight.active) { return; }
    var args = readArguments(fields);
    if (args === null) { return; }
    resultEl.textContent = '';
    var started = Date.now();
    flight.start();
    stateEl.textContent = '请求已送出，等待宿主返回…';
    fetch('/api/tool', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      cache: 'no-store',
      body: JSON.stringify({ name: action.tool, arguments: args })
    }).then(function (response) {
      return response.text().then(function (raw) {
        return {
          status: response.status,
          ok: response.status >= 200 && response.status < 300,
          raw: raw,
          data: parsePayload(raw),
          bytes: byteLength(raw),
          elapsed: Date.now() - started
        };
      });
    }).then(function (outcome) {
      flight.finish();
      stateEl.textContent = outcome.ok
        ? '宿主已返回：HTTP ' + outcome.status
        : '宿主拒绝：HTTP ' + outcome.status;
      showActionResult(resultEl, action, outcome);
    }).catch(function (error) {
      flight.finish();
      stateEl.textContent = '请求未到达宿主';
      showActionResult(resultEl, action, {
        status: 0, ok: false, raw: '', data: null, bytes: 0,
        elapsed: Date.now() - started,
        error: String(error && error.message ? error.message : error)
      });
    });
  }

  function actionCard(action, definition, flight) {
    var card = el('article', 'action');
    card.setAttribute('data-tool', action.tool);
    var head = el('header', 'action-head');
    head.appendChild(el('h3', 'action-name', action.tool));
    var tags = el('div', 'action-tags');
    tags.appendChild(el('span', 'badge badge-launch', String(action.launch)));
    (action.effects || []).forEach(function (effect) {
      tags.appendChild(el('span', 'badge badge-' + effect, effect));
    });
    if (action.cost === 'heavy') { tags.appendChild(el('span', 'badge badge-heavy', '重')); }
    head.appendChild(tags);
    card.appendChild(head);
    var resultEl = el('div', 'action-result');

    if (!definition) {
      var unknown = el('div', 'unsupported');
      unknown.appendChild(el('p', 'unsupported-title',
        '宿主没有公布这个工具的定义：输入形状未知，这里不渲染发起控件。'));
      unknown.appendChild(el('p', 'meta', '原因：' + String(action.note || DASH)));
      unknown.appendChild(el('p', 'meta', '路线：' + String(action.route || DASH)));
      card.appendChild(unknown);
      card.appendChild(resultEl);
      return card;
    }

    var schema = definition.inputSchema && typeof definition.inputSchema === 'object'
      ? definition.inputSchema : {};
    var properties = schema.properties && typeof schema.properties === 'object'
      ? schema.properties : {};
    var requiredList = Array.isArray(schema.required) ? schema.required : [];
    var renderable = [];
    var blocked = [];
    var omitted = [];
    Object.keys(properties).forEach(function (name) {
      var info = classifyProperty(properties[name]);
      var required = requiredList.indexOf(name) >= 0;
      if (info.control) {
        renderable.push({ name: name, property: properties[name], required: required });
      } else if (required) {
        blocked.push(name + '（' + info.shape + '）');
      } else {
        omitted.push(name + '（' + info.shape + '）');
      }
    });

    if (action.launch === 'declared_only' || blocked.length) {
      var unsupported = el('div', 'unsupported');
      unsupported.appendChild(el('p', 'unsupported-title',
        action.launch === 'declared_only'
          ? '这一行声明为 declared_only：原因与路线在这里，发起控件不渲染。'
          : '这个输入形状需要命令行 / 接口调用。'));
      if (blocked.length) {
        unsupported.appendChild(el('p', 'meta', '必填而不可渲染的字段：' + blocked.join('、')));
      }
      if (action.launch !== 'declared_only' && omitted.length) {
        unsupported.appendChild(el('p', 'meta', '可选而未渲染的字段：' + omitted.join('、')));
      }
      unsupported.appendChild(el('p', 'meta', '原因：' + String(action.note || DASH)));
      unsupported.appendChild(el('p', 'meta', '路线：' + String(action.route || DASH)));
      card.appendChild(unsupported);
      card.appendChild(resultEl);
      return card;
    }

    card.appendChild(el('p', 'action-note', String(action.note || '')));
    if (omitted.length) {
      card.appendChild(el('p', 'action-omit',
        '可选字段 ' + omitted.join('、') + ' 不从这里发送：这个输入形状需要命令行 / 接口调用。'));
    }

    var fields = renderable.map(function (item) {
      return actionField(item.name, item.property, item.required);
    });
    var form = el('form', 'action-form');
    form.setAttribute('novalidate', 'novalidate');
    fields.forEach(function (field) { form.appendChild(field.node); });
    var submit = el('div', 'action-submit');
    var button = el('button', 'action-run', '发起');
    button.type = 'submit';
    var stateEl = el('span', 'action-state', '待命');
    stateEl.setAttribute('aria-live', 'polite');
    submit.appendChild(button);
    submit.appendChild(stateEl);
    form.appendChild(submit);
    form.addEventListener('submit', function (event) {
      event.preventDefault();
      runAction(action, fields, stateEl, resultEl, flight);
    });
    flight.register(button);
    card.appendChild(form);
    card.appendChild(resultEl);
    return card;
  }

  function renderActions(panel, body, results) {
    var rows = Array.isArray(panel.actions) ? panel.actions : [];
    if (!rows.length) {
      body.appendChild(el('p', 'empty', panel.empty_state || '声明里没有工具行：没有可发起的调用。'));
      return;
    }
    var source = results[0];
    var tools = source && source.ok && Array.isArray(source.data) ? source.data : null;
    var published = {};
    if (tools) {
      tools.forEach(function (tool) {
        if (tool && typeof tool.name === 'string') { published[tool.name] = tool; }
      });
    }
    var launchable = rows.filter(function (row) { return row.launch !== 'declared_only'; }).length;
    body.appendChild(el('p', 'meta',
      '声明 ' + rows.length + ' 行：可发起 ' + launchable + '，declared_only '
        + (rows.length - launchable) + '。'));
    if (!tools) {
      body.appendChild(el('p', 'meta', '宿主没有公布工具定义：每一行只按声明显示原因与路线。'));
    }
    var list = el('div', 'actions');
    var flight = flightControl();
    rows.forEach(function (action) {
      list.appendChild(actionCard(action, published[action.tool], flight));
    });
    body.appendChild(list);
  }

  var renderers = {
    capability_map: renderCapabilityMap,
    tasks: renderTasks,
    timeline: renderTimeline,
    narration: renderNarration,
    gaps: renderGaps,
    handcalc: renderHandcalc,
    actions: renderActions
  };

  // A source that carries parameters is a template: its path names a resource
  // only after the caller fills those parameters in. A literal fetch of the
  // template would ask for something that does not exist, so the panel never
  // does that and never reports it as a gap of the host.
  function sourceParameters(source) {
    var declared = source && source.parameters;
    if (!Array.isArray(declared)) { return []; }
    return declared.filter(function (name) { return !!name; });
  }

  function isTemplateSource(source) {
    return sourceParameters(source).length > 0;
  }

  // Where the per-item rows come from: the declared templates, spelled out.
  function templateNote(sources) {
    var templates = sources.filter(isTemplateSource);
    if (!templates.length) { return null; }
    var note = el('p', 'meta');
    note.appendChild(el('span', null, '逐条目来源（声明为带参数的模板，按条目填参数后取址）：'));
    templates.forEach(function (source) {
      note.appendChild(el('div', 'meta',
        source.method + ' ' + source.path + '（参数：' + sourceParameters(source).join('、') + '）'));
    });
    return note;
  }

  function loadPanel(panel, body) {
    var sources = panel.sources || [];
    var direct = sources.filter(function (source) { return !isTemplateSource(source); });
    Promise.all(direct.map(fetchJson)).then(function (results) {
      body.textContent = '';
      results.forEach(function (result, index) {
        if (result.ok) { return; }
        var note = el('p', 'panel-error');
        note.appendChild(el('strong', null, '面板缺口（source=host, status=error）：'));
        note.appendChild(el('span', null, result.error));
        note.appendChild(el('div', 'meta', '来源：' + direct[index].method + ' ' + direct[index].path));
        body.appendChild(note);
      });
      var where = templateNote(sources);
      if (where) { body.appendChild(where); }
      var renderer = renderers[panel.id];
      if (!renderer) {
        body.appendChild(el('p', 'empty', panel.empty_state || '这个面板还没有渲染器。'));
        return;
      }
      renderer(panel, body, results);
    });
  }

  function load() {
    panelsEl.textContent = '';
    statusEl.textContent = '加载中…';
    fetch('/api/panels', { headers: { 'Accept': 'application/json' }, cache: 'no-store' })
      .then(function (response) {
        return response.text().then(function (raw) {
          if (!response.ok) {
            throw new Error('HTTP ' + response.status + (raw ? '：' + raw.slice(0, 200) : ''));
          }
          return JSON.parse(raw);
        });
      })
      .then(function (declaration) {
        var panels = declaration && declaration.panels ? declaration.panels : [];
        if (!panels.length) {
          panelsEl.appendChild(el('p', 'empty', 'web 组件没有声明任何面板。'));
          statusEl.textContent = '没有面板声明';
          return;
        }
        panels.forEach(function (panel) {
          var section = el('section', 'panel');
          section.setAttribute('aria-labelledby', 'panel-title-' + panel.id);
          var head = el('header', 'panel-head');
          var title = el('h2', null, panel.title || panel.id);
          title.id = 'panel-title-' + panel.id;
          head.appendChild(title);
          head.appendChild(el('p', 'purpose', panel.purpose || ''));
          section.appendChild(head);
          var honesty = el('ul', 'honesty');
          (panel.honesty || []).forEach(function (rule) {
            honesty.appendChild(el('li', null, rule));
          });
          section.appendChild(honesty);
          var body = el('div', 'panel-body');
          body.appendChild(el('p', 'pending', '读取中…'));
          section.appendChild(body);
          panelsEl.appendChild(section);
          loadPanel(panel, body);
        });
        statusEl.textContent = '面板 ' + panels.length + ' 个（声明来自 web 组件）';
      })
      .catch(function (error) {
        panelsEl.textContent = '';
        var note = el('p', 'panel-error');
        note.appendChild(el('strong', null, '面板声明不可用：'));
        note.appendChild(el('span', null, String(error && error.message ? error.message : error)));
        panelsEl.appendChild(note);
        statusEl.textContent = '面板声明不可用';
      });
  }

  if (refreshEl) {
    refreshEl.addEventListener('click', function () { load(); });
  }
  load();
})();
