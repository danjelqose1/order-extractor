const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const sheets = require('../docs/js/production-sheet.js');
const fixture = require('./fixtures/perfect_cut_order.json');
const productionOrders = require('./fixtures/mother_sheet_orders.json');

function workflow(){
  const ctx={DIMENSION_TOLERANCE_MM:1,UNKNOWN_CLIENT_LABEL:'(Unknown Client)'};
  ctx.window=ctx;
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../docs/js/platform-workflows.js'),'utf8'),ctx);
  return ctx;
}
function prepared(){
  const ctx=workflow();
  const rows=ctx.convertOrderToProcessingEntry(structuredClone(fixture)).rows;
  const options={normalizeLPtoG:true,decimalSeparator:'comma',groupDimensions:false,mergeAcrossOrders:false};
  return {rows,options,preview:ctx.generateMotherSheet(rows,options)};
}
test('captures exact prepared rows, headers and quantities once without mutation',()=>{
  const processing=prepared(), before=JSON.stringify(processing);
  const captured=sheets.capture(processing);
  assert.equal(captured.source.text,processing.preview.text);
  assert.equal(captured.source.row_count,8);
  assert.equal(captured.source.piece_count,22);
  assert.deepEqual(Array.from(captured.source.glass_headers),Array.from(processing.preview.groups,g=>g.headerText));
  assert.equal(JSON.stringify(processing),before);
});
test('source signature changes for provenance and prepared display edits',()=>{
  const processing=prepared(), original=sheets.capture(processing).signature;
  processing.preview.groups[0].lines[0].originRows[0].position='changed';
  assert.notEqual(sheets.capture(processing).signature,original);
  const updated=sheets.capture(processing).signature;
  processing.preview.text+='\nChanged note';
  assert.notEqual(sheets.capture(processing).signature,updated);
});
test('empty, busy and invalid source rows cannot be printed as plausible data',()=>{
  assert.throws(()=>sheets.capture({preview:{groups:[],text:''}}),/Add orders/);
  const processing=prepared();
  assert.throws(()=>sheets.capture(processing,true),/busy/);
  processing.preview.groups[0].lines[0].qty=0;
  assert.throws(()=>sheets.capture(processing),/invalid dimensions or quantities/);
});

test('the three production orders yield 22 grouped lines, 50 IGUs and 36.947 m²',()=>{
  const ctx=workflow();
  const rows=productionOrders.flatMap(order=>ctx.convertOrderToProcessingEntry(order).rows);
  const original=JSON.stringify(rows);
  for(const groupDimensions of [true,false]) for(const mergeAcrossOrders of [true,false]){
    const options={decimalSeparator:'dot',groupDimensions,mergeAcrossOrders};
    const preview=ctx.generateMotherSheet(rows,options);
    const {source}=sheets.capture({preview, rows, options});
    assert.equal(source.piece_count,50);
    assert.equal(source.row_count,groupDimensions ? 22 : 48);
    assert.deepEqual(Array.from(preview.groups,g=>g.areaValue),[35.054020,1.892848]);
    assert.deepEqual(Array.from(preview.groups,g=>g.lines.reduce((sum,line)=>sum+line.qty,0)),[46,4]);
    assert.equal(preview.meta.totalAreaValue,36.946868);
    assert.equal(preview.meta.totalAreaText,'Total area: 36.947 m²');
    assert.match(source.text,/33\.1F .*35\.054 m²/);
    assert.match(source.text,/33\.1SANT .*1\.893 m²/);
    assert.match(source.text,/Total area: 36\.947 m²/);
    assert.equal(preview.groups.flatMap(g=>g.lines).flatMap(l=>l.originRows).length,48);
  }
  assert.equal(JSON.stringify(rows),original);
});

test('single orders and replacements recompute from edited dimensions and quantities',()=>{
  const ctx=workflow();
  const options={decimalSeparator:'dot'};
  const [first,second]=productionOrders;
  const rows=ctx.convertOrderToProcessingEntry(first).rows;
  const secondRows=ctx.convertOrderToProcessingEntry(second).rows;
  const original=ctx.generateMotherSheet(rows,options);
  const edited={...first,rows:[{...first.rows[0],dimension:'1000x1000',quantity:3},...first.rows.slice(2)]};
  const editedRows=ctx.convertOrderToProcessingEntry(edited).rows;
  assert.equal(original.meta.totalAreaValue,15.867432);
  assert.equal(ctx.generateMotherSheet(editedRows,options).meta.totalAreaValue,17.873364);
  const combined=ctx.generateMotherSheet([...editedRows,...secondRows],options);
  assert.equal(combined.meta.totalAreaValue,27.823780);
  assert.equal(ctx.generateMotherSheet(editedRows,options).meta.rows,23);
  assert.equal(ctx.generateMotherSheet([],options).meta.totalAreaValue,null);
});

test('grouping keeps both order origins and adds each area before choosing a representative size',()=>{
  const ctx=workflow();
  const base={width:500,height:1000,qty:2,position:'1',key:7,composition_raw:'A'};
  const rows=[
    {...base,orderId:'A'},
    {...base,orderId:'B',qty:3},
    {...base,orderId:'B',qty:4,width:501},
  ];
  const preview=ctx.generateMotherSheet(rows,{groupDimensions:true,mergeAcrossOrders:true});
  const [group]=preview.groups;
  const [line]=group.lines;
  assert.equal(group.lines.length,1);
  assert.equal(line.qty,9);
  assert.deepEqual(Array.from(line.originRows,row=>row.orderId),['A','B','B']);
  assert.equal(group.areaValue,4.504);
});

test('areas round only at display and shaped rows use the cutting blank in mm',()=>{
  const ctx=workflow();
  const order={id:1,rows:[
    {dimension:'20.25x20',quantity:1,type:'A',shape:'trapezoid',is_rectangular:false,area:0.2},
    {dimension:'20,25×20',quantity:1,type:'B',area:0.1},
    {dimension:'1000.5x1000',quantity:1,type:'C'},
  ]};
  const rows=ctx.convertOrderToProcessingEntry(order).rows;
  const options={decimalSeparator:'comma',dimensionUnit:'cm'};
  const small=ctx.generateMotherSheet(rows.slice(0,2),options);
  assert.deepEqual(Array.from(small.groups,g=>g.areaDisplay),['0,000 m²','0,000 m²']);
  assert.equal(small.groups[0].areaValue,0.000405);
  assert.equal(small.meta.totalAreaText,'Total area: 0,001 m²');
  assert.equal(ctx.generateMotherSheet(rows,options).groups[2].areaDisplay,'1,001 m²');
  const invalid=ctx.generateMotherSheet([...rows,{...rows[0],qty:0}],{...options,groupDimensions:true});
  assert.equal(invalid.meta.totalAreaValue,null);
  assert.throws(()=>sheets.capture({preview:invalid}),/invalid dimensions or quantities/);
});
