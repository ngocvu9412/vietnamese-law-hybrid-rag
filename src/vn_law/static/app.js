'use strict';
(() => {
  const byId = (id) => document.getElementById(id);
  const node = (tag, text, className) => {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = String(text);
    if (className) el.className = className;
    return el;
  };
  const status = (text) => { byId('status').textContent = text; };
  byId('status').setAttribute('aria-live', 'polite');
  byId('status').setAttribute('aria-atomic', 'true');
  byId('answer').setAttribute('aria-label', 'Kết quả tra cứu');
  byId('evidence').setAttribute('aria-label', 'Chứng cứ và trích dẫn');
  const sources = node('section');
  sources.id = 'sources';
  sources.setAttribute('aria-label', 'Danh sách nguồn PDF');
  byId('coverage').parentElement.before(sources);
  const messages = {
    400: 'Yêu cầu không phù hợp với cấu hình hiện tại.',
    401: 'Cần nhập API token hợp lệ trong Cấu hình truy cập.',
    404: 'Không tìm thấy nguồn gốc được yêu cầu.',
    411: 'Yêu cầu thiếu thông tin độ dài.',
    413: 'Yêu cầu quá lớn. Vui lòng rút ngắn câu hỏi.',
    422: 'Vui lòng kiểm tra câu hỏi, ngày và số điều.',
    429: 'Quá nhiều yêu cầu. Vui lòng thử lại sau ít giây.',
    503: 'Cơ sở dữ liệu hoặc bộ nguồn chưa sẵn sàng. Không có kết luận pháp lý được tạo.'
  };
  async function request(path, options = {}, binary = false) {
    const headers = new Headers(options.headers);
    const token = byId('token').value.trim();
    if (token) headers.set('Authorization', `Bearer ${token}`);
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 120000);
    try {
      const response = await fetch(path, {...options, headers, signal: controller.signal, cache: 'no-store', redirect: 'error'});
      if (!response.ok) throw new Error(messages[response.status] || 'Không thể xử lý yêu cầu. Vui lòng thử lại.');
      return binary ? await response.blob() : await response.json();
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('Yêu cầu quá thời gian chờ. Vui lòng thử lại.');
      if (error instanceof TypeError) throw new Error('Không kết nối được máy chủ. Kiểm tra kết nối và thử lại.');
      throw error;
    } finally { clearTimeout(timeout); }
  }
  function pdfButton(doc) {
    const button = node('button', 'Tải PDF gốc');
    button.type = 'button';
    button.setAttribute('aria-label', `Tải PDF gốc: ${doc.title || doc.id}`);
    button.addEventListener('click', async () => {
      button.disabled = true;
      try {
        const blob = await request(`/v1/sources/${encodeURIComponent(doc.id)}/pdf`, {}, true);
        const url = URL.createObjectURL(blob);
        const link = node('a', 'PDF');
        link.href = url;
        link.download = 'van-ban-goc.pdf';
        document.body.append(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 60000);
        status('Đã tải PDF gốc. Đối chiếu nội dung trích xuất với tài liệu này.');
      } catch (error) { status(error.message); }
      finally { button.disabled = false; }
    });
    return button;
  }
  function expansion(title, text) {
    const details = node('details');
    details.append(node('summary', title), node('pre', text || 'Chưa có ngữ cảnh nguồn.'));
    return details;
  }
  function render(data) {
    const result = data.result || {};
    const evidence = data.evidence || {};
    const answer = byId('answer');
    answer.replaceChildren(node('h2', 'Kết quả — trích xuất nguyên văn'));
    answer.append(node('p', result.answer || 'Chưa đủ căn cứ để trả lời.', 'preserve'));
    answer.append(node('p', `Ngày tham chiếu: ${result.as_of_date || 'Chưa xác định'} · Bản dữ liệu: ${result.release_id || 'Chưa xác định'}`, 'metadata'));
    const limitations = node('ul', undefined, 'warnings');
    for (const warning of new Set([...(result.limitations || []), ...(evidence.warnings || [])])) {
      limitations.append(node('li', warning));
    }
    if (result.needs_clarification) limitations.append(node('li', 'Cần bổ sung thông tin hoặc nguồn đã xác minh; chưa đủ căn cứ kết luận.'));
    answer.append(limitations);
    const container = byId('evidence');
    container.replaceChildren(node('h2', 'Chứng cứ và ngữ cảnh đầy đủ'));
    const hits = evidence.hits || [];
    if (!hits.length) container.append(node('p', 'Không có chứng cứ phù hợp với bộ lọc hiện tại.'));
    for (const hit of hits) {
      const card = node('article', undefined, 'evidence-card');
      const doc = hit.document || {};
      card.append(node('h3', hit.citation || doc.title || 'Nguồn chưa xác định'));
      card.append(node('p', hit.validity === 'verified' ? 'Trạng thái nguồn: đã xác minh theo dữ liệu rà soát.' : 'Chưa xác minh nguồn hoặc hiệu lực — không khẳng định đang áp dụng.', 'warnings'));
      card.append(node('blockquote', (hit.chunk || {}).original_text || 'Thiếu nguyên văn.'));
      card.append(expansion('Mở toàn bộ điều / ngữ cảnh cha', (hit.parent || {}).text));
      for (const related of hit.related || []) {
        card.append(expansion(related.citation || 'Quy định liên quan — cần kiểm tra', (related.parent || {}).text));
      }
      if (doc.id) card.append(pdfButton(doc));
      container.append(card);
    }
    status(result.status === 'abstained' ? 'Chưa đủ căn cứ trả lời. Xem giới hạn và chứng cứ bên dưới.' : 'Đã tra cứu. Kết quả là trích xuất, không phải tư vấn pháp lý.');
  }
  let loadingSources = false;
  async function loadSources() {
    if (loadingSources) return;
    loadingSources = true;
    byId('reload').disabled = true;
    sources.setAttribute('aria-busy', 'true');
    status('Đang nạp danh sách nguồn…');
    try {
      const [data, review] = await Promise.all([request('/v1/sources'), request('/v1/review-queue')]);
      const selected = byId('document').value;
      const all = node('option', 'Tất cả văn bản'); all.value = '';
      byId('document').replaceChildren(all);
      sources.replaceChildren(node('h2', 'Nguồn tài liệu'));
      const list = node('ul', undefined, 'source-list');
      for (const doc of data.sources || []) {
        const label = [doc.document_number, doc.title || doc.id].filter(Boolean).join(' — ');
        const option = node('option', label); option.value = doc.id;
        byId('document').append(option);
        const item = node('li');
        item.append(node('span', label), pdfButton(doc)); list.append(item);
      }
      byId('document').value = selected;
      sources.append(list);
      byId('coverage').textContent = JSON.stringify({sources: data.sources, review_queue: review.items}, null, 2);
      status(`Đã nạp ${(data.sources || []).length} nguồn. Hiệu lực cần được kiểm chứng riêng.`);
    } catch (error) {
      sources.replaceChildren();
      byId('coverage').textContent = 'Chưa nạp được phạm vi dữ liệu.';
      status(error.message);
    } finally {
      loadingSources = false;
      byId('reload').disabled = false;
      sources.setAttribute('aria-busy', 'false');
    }
  }
  byId('reload').addEventListener('click', loadSources);
  let asking = false;
  byId('query').addEventListener('submit', async (event) => {
    event.preventDefault();
    if (asking || !byId('query').reportValidity()) return;
    const question = byId('question').value.trim();
    if (question.length < 2) { status('Vui lòng nhập câu hỏi có ít nhất hai ký tự.'); return; }
    asking = true;
    byId('submit').disabled = true;
    byId('answer').setAttribute('aria-busy', 'true');
    byId('answer').replaceChildren(); byId('evidence').replaceChildren();
    status('Đang tra cứu nguồn cục bộ…');
    try {
      render(await request('/v1/questions', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question, as_of_date: byId('date').value || null,
          mode: byId('mode').value, document_id: byId('document').value || null,
          article_number: byId('article').value.trim() || null, generate: false})
      }));
    } catch (error) { status(error.message); }
    finally {
      asking = false; byId('submit').disabled = false;
      byId('answer').setAttribute('aria-busy', 'false');
    }
  });
  // Tokens remain in this password field only: no URL, storage, or logs.
  loadSources();
})();
