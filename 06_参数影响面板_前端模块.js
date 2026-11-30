/* ---------- 参数影响模块：式(36) 降阶代理 + 时间轴相似缩放 ----------
   代理系数由 q4_sweep.py（11 次二维浅水–Voellmy 解）拟合，见 q4_out/proxy.json
   模型：ln Y = a + b_V ln(V0/V_ref) + b_mu ln(mu/mu_ref) + b_xi ln(xi/xi_ref)
   用法：以当前情景的实测解为锚，当前值 = 实测值 × 代理比值（默认参数下与实测严格相等）
   可用 URL 指定初值：?mu=0.15&xi=600&v0=95.7（便于复现与校验）
------------------------------------------------------------------------- */
(function(){
  try{
    var PR = __PROXY__;
    if(!PR || !PR.coef) return;
    var box = document.getElementById('pmod');
    if(!box) return;

    var DEF = {mu:0.12, xi:300, rho:2100, phi:0.55};
    var cur = {mu:DEF.mu, xi:DEF.xi, v0:63.8, rho:DEF.rho, phi:DEF.phi};
    var CAP = PR.cap || 90.4;

    function mdl(k, v0, mu, xi){
      var c = PR.coef[k];
      if(!c) return 1;
      return Math.exp(c[0] + c[1]*Math.log(v0/PR.V_REF)
                        + c[2]*Math.log(mu/PR.MU_REF)
                        + c[3]*Math.log(xi/PR.XI_REF));
    }
    function scen(){
      try{ return SCEN[scenIdx] || {vol:63.8, arr:{}}; }catch(e){ return {vol:63.8, arr:{}}; }
    }
    function baseFirst(){
      var a = scen().arr || {}, m = null;
      for(var k in a){
        if(k === '吉隆口岸') continue;
        var v = a[k];
        if(v === null || v === undefined) continue;
        if(m === null || v < m) m = v;
      }
      return m;
    }
    function fmt(v, d){
      return (v === null || v === undefined || !isFinite(v)) ? '—' : v.toFixed(d);
    }
    var TBL = document.getElementById('pt');

    function refresh(){
      var S = scen(), vB = S.vol || 63.8, arr = S.arr || {};
      /* 代理比值（相对当前情景基准参数） */
      var rF = mdl('first', cur.v0, cur.mu, cur.xi) / mdl('first', vB, 0.12, 300);
      var rT = mdl('town',  cur.v0, cur.mu, cur.xi) / mdl('town',  vB, 0.12, 300);
      var rP = mdl('port',  cur.v0, cur.mu, cur.xi) / mdl('port',  vB, 0.12, 300);

      var bF = baseFirst(), bT = arr['吉隆镇'], bP = arr['吉隆口岸'];
      var tF = (bF !== null && bF !== undefined) ? bF*rF : null;
      var tT = (bT !== null && bT !== undefined) ? bT*rT : null;
      var tP = (bP !== null && bP !== undefined) ? bP*rP : mdl('port', cur.v0, cur.mu, cur.xi);

      var tOK = (tP !== null && tP <= CAP);
      var bOK = (bP !== null && bP !== undefined && bP <= CAP);
      var win  = (tOK && tF !== null) ? (tP - tF) : null;
      var bWin = (bOK && bF !== null) ? (bP - bF) : null;

      var hT = mdl('townh', cur.v0, cur.mu, cur.xi);
      var bH = mdl('townh', vB, 0.12, 300);
      var uT = mdl('townu', cur.v0, cur.mu, cur.xi);
      var bU = mdl('townu', vB, 0.12, 300);
      var pI = cur.rho*uT*uT/1e6, bI = 2100*bU*bU/1e6;      /* MPa */

      window.PK = (tT && bT) ? (tT/bT) : 1;                  /* 时间轴缩放 */

      var rows = [
        ['指标', '基准', '当前'],
        ['上游首达', fmt(bF,1), fmt(tF,1)],
        ['吉隆镇',   fmt(bT,1), fmt(tT,1)],
        ['口岸',     bOK?fmt(bP,1):'未达', tOK?fmt(tP,1):'未达'],
        ['预警窗口', fmt(bWin,1), fmt(win,1)],
        ['镇区水深/m', fmt(bH,1), fmt(hT,1)],
        ['冲击压强/MPa', fmt(bI,2), fmt(pI,2)]
      ];
      var html = '';
      for(var i=0;i<rows.length;i++){
        html += '<tr' + (i===0 ? ' class="hd2"' : '') + '><td>' + rows[i][0] +
                '</td><td>' + rows[i][1] + '</td><td>' + rows[i][2] + '</td></tr>';
      }
      if(TBL) TBL.innerHTML = html;

      var k = window.PK, nt = document.getElementById('pnote');
      if(nt){
        nt.innerHTML = 'k = ' + k.toFixed(2) + '（' +
          (k > 1.02 ? '更慢' : (k < 0.98 ? '更快' : '与基准一致')) + '）　M = ρφV = ' +
          (cur.rho*0.55*cur.v0/1000).toFixed(0) + ' Mt；ρ、φ 不进入式(27)动量方程。';
      }
    }

    function syncLabels(){
      var m = {'mu':'v_mu','xi':'v_xi','v0':'v_v0','rho':'v_rho','phi':'v_phi'};
      var d = {'mu':3,'xi':0,'v0':1,'rho':0,'phi':2};
      for(var k in m){
        var l = document.getElementById(m[k]);
        if(l) l.textContent = (d[k] === 0) ? String(Math.round(cur[k])) : cur[k].toFixed(d[k]);
        var s = document.getElementById('s_' + k);
        if(s) s.value = cur[k];
      }
    }

    function bind(id, key){
      var s = document.getElementById(id);
      if(!s) return;
      s.addEventListener('input', function(){
        var v = parseFloat(s.value);
        if(isFinite(v)){ cur[key] = v; }
        syncLabels();
        refresh();
      });
    }
    bind('s_mu','mu'); bind('s_xi','xi'); bind('s_v0','v0');
    bind('s_rho','rho'); bind('s_phi','phi');

    function resetAll(){
      var S = scen();
      cur.mu = DEF.mu; cur.xi = DEF.xi; cur.rho = DEF.rho; cur.phi = DEF.phi;
      cur.v0 = S.vol || 63.8;
      syncLabels();
      refresh();
    }

    /* URL 覆盖（用于复现 / 校验） */
    (function(){
      var q = location.search.replace(/^\?/, '').split('&'), got = false;
      for(var i=0;i<q.length;i++){
        var kv = q[i].split('=');
        if(kv.length !== 2) continue;
        var key = kv[0], val = parseFloat(kv[1]);
        if(!isFinite(val)) continue;
        if(key === 'mu' || key === 'xi' || key === 'v0' || key === 'rho' || key === 'phi'){
          cur[key] = val; got = true;
        }
      }
      return got;
    })();

    var pick = document.getElementById('pick');
    if(pick){
      for(var i=0;i<pick.children.length;i++){
        pick.children[i].addEventListener('click', function(){ setTimeout(resetAll, 0); });
      }
    }
    var pb = document.getElementById('preset');
    if(pb) pb.onclick = resetAll;

    syncLabels();
    refresh();
    window.PARAM_REFRESH = refresh;     /* 便于外部调用 */
  }catch(e){
    var p = document.getElementById('pmod');
    if(p) p.innerHTML = '<div class="hd">参数面板不可用：' + (e && e.message ? e.message : e) +
                        '</div>';
  }
})();
