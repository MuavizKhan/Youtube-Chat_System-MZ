const assert=require("node:assert/strict");
const test=require("node:test");
const {parseModernPanelTranscript}=require("../chrome-extension/modern_panel_parser.js");
function row(timestamp,text,seek){return {macroMarkersPanelItemViewModel:{item:{timelineItemViewModel:{
 timestamp:{simpleText:timestamp},
 ...(seek===undefined?{}:{onTap:{innertubeCommand:{watchEndpoint:{startTimeSeconds:seek}}}}),
 contentItems:[{transcriptSegmentViewModel:{
  simpleText:text,style:"TIMELINE_VIEW_STYLE_MODERN_INLINE_TIMESTAMPS",timestamp,
  timestampA11yLabel:timestamp,timestampUtf16Length:timestamp.length,
  textUtf16Length:text.length,
  accessibilityHint:"Double tap to skip to this point in the video.",
  darkThemeColorPalette:{},lightThemeColorPalette:{}
 }}]
}}}};}
function response() {
    return {
        content: {
            engagementPanelSectionListRenderer: {
                content: {
                    sectionListRenderer: {
                        contents: [
                            {
                                itemSectionRenderer: {
                                    header: {
                                        macroMarkersPanelItemViewModel: {
                                            item: {
                                                timelineChapterViewModel: { title: "Opening" }
                                            }
                                        }
                                    }
                                }
                            },
                            {
                                itemSectionRenderer: {
                                    contents: [
                                        row("0:00", "Intro.", 0),
                                        row("15:00", "Main discussion.", 900),
                                        row("31:40", "Conclusion.", 1900)
                                    ]
                                }
                            }
                        ]
                    }
                }
            }
        }
    };
}
function context(overrides={}){return {expected_video_id:"AbCdEfGhIjK",selected_video_id:"AbCdEfGhIjK",
 selected_track_vss_id:".ar",selected_track_evidence:[],selected_track_metadata_proven:false,
 requested_track:{language_code:"ar",kind:"standard",vss_id:".ar"},video_duration_seconds:2000,...overrides};}
test("parses item-owned timestamps and skips chapter-only headers",()=>{
 const p=parseModernPanelTranscript(response(),context());
 assert.deepEqual(p.snippets.map(x=>x.start),[0,900,1900]);
 assert.deepEqual(p.snippets.map(x=>x.duration),[0,0,0]);
 assert.equal(p.browser_diagnostic.timestamp_source,"timelineItemViewModel.timestamp");
 assert.equal(p.browser_diagnostic.chapter_headers_skipped,1);
 assert.equal(p.browser_diagnostic.final_coverage,0.95);
});
test("rejects item timestamp and seek mismatch",()=>{
 const d=response();d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents[0].macroMarkersPanelItemViewModel.item.timelineItemViewModel.onTap.innertubeCommand.watchEndpoint.startTimeSeconds=7;
 assert.throws(()=>parseModernPanelTranscript(d,context()),e=>e.errorCode==="TRANSCRIPT_PANEL_TIMING_MISMATCH");
});
test("rejects wrong video or track",()=>{
 assert.throws(()=>parseModernPanelTranscript(response(),context({selected_video_id:"ZyXwVuTsRqP"})),e=>e.errorCode==="TRANSCRIPT_PANEL_VIDEO_MISMATCH");
 assert.throws(()=>parseModernPanelTranscript(response(),context({selected_track_vss_id:".en"})),e=>e.errorCode==="TRANSCRIPT_PANEL_TRACK_MISMATCH");
});
test("rejects panel coverage below 95 percent",()=>{
 const d=response();const last=d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents[2].macroMarkersPanelItemViewModel.item.timelineItemViewModel;
 last.timestamp.simpleText="29:00";last.onTap.innertubeCommand.watchEndpoint.startTimeSeconds=1740;
 assert.throws(()=>parseModernPanelTranscript(d,context()),e=>e.errorCode==="TRANSCRIPT_PANEL_INCOMPLETE");
});
test("rejects continuation-bearing response",()=>{
 const d=response();d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents.push({continuationItemRenderer:{continuationEndpoint:{token:"next"}}});
 assert.throws(()=>parseModernPanelTranscript(d,context()),e=>e.errorCode==="TRANSCRIPT_PANEL_INCOMPLETE");
});
test("accepts panel-owned language and kind proof",()=>{
 const e=[{language_code:"ar",track_kind:"standard",source:"selected_track_node"}];
 const p=parseModernPanelTranscript(response(),context({selected_track_evidence:e,selected_track_metadata_proven:true}));
 assert.equal(p.browser_diagnostic.track_identity_source,"modern_panel_selected_language_and_kind");
});

test("extracts transcript text from populated fallback text containers",()=>{
 const d=response();
 const rows=d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents;
 const first=rows[0].macroMarkersPanelItemViewModel.item.timelineItemViewModel.contentItems[0].transcriptSegmentViewModel;
 first.simpleText="";
 first.content={runs:[{text:"Intro."}]};
 const second=rows[1].macroMarkersPanelItemViewModel.item.timelineItemViewModel.contentItems[0].transcriptSegmentViewModel;
 delete second.simpleText;
 second.text={simpleText:"Main discussion."};
 const third=rows[2].macroMarkersPanelItemViewModel.item.timelineItemViewModel.contentItems[0].transcriptSegmentViewModel;
 delete third.simpleText;
 third.runs=[{text:"Conclu"},{text:"sion."}];
 const parsed=parseModernPanelTranscript(d,context());
 assert.deepEqual(parsed.snippets.map(x=>x.text),["Intro.","Main discussion.","Conclusion."]);
 assert.equal(parsed.browser_diagnostic.panel_parser,"service_worker_modern_panel_parser_v3");
});

test("reports bounded structural diagnostics without leaking transcript text when no text can be extracted",()=>{
 const d=response();
 const rows=d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents;
 for(const row of rows){
  const part=row.macroMarkersPanelItemViewModel.item.timelineItemViewModel.contentItems[0].transcriptSegmentViewModel;
  part.simpleText="";
  part.content={runs:[{text:""}]};
  part.text={simpleText:""};
  part.debugText="PRIVATE_TRANSCRIPT_SENTINEL";
 }
 assert.throws(()=>parseModernPanelTranscript(d,context()),error=>{
  assert.equal(error.errorCode,"TRANSCRIPT_PANEL_INCOMPLETE");
  const diagnostic=error.browserDiagnostic;
  assert.equal(diagnostic.reason,"modern_panel_no_usable_transcript_text");
  assert.equal(diagnostic.section_count,2);
  assert.equal(diagnostic.row_count,3);
  assert.equal(diagnostic.timeline_item_count,3);
  assert.equal(diagnostic.content_item_count,3);
  assert.equal(diagnostic.recognized_text_fragment_count,0);
  assert.equal(diagnostic.empty_text_fragment_count,3);
  assert.ok(Array.isArray(diagnostic.sample_segment_shapes));
  assert.ok(!JSON.stringify(diagnostic).includes("PRIVATE_TRANSCRIPT_SENTINEL"));
  assert.ok(!JSON.stringify(diagnostic).includes("Main discussion."));
  return true;
 });
});

test("does not discard transcript simpleText when timestamp style and timestamp metadata are also present",()=>{
 const parsed=parseModernPanelTranscript(response(),context());
 assert.deepEqual(parsed.snippets.map(x=>x.text),["Intro.","Main discussion.","Conclusion."]);
 assert.equal(parsed.browser_diagnostic.recognized_text_fragment_count,3);
 assert.equal(parsed.browser_diagnostic.timestamp_only_items_skipped,0);
});

test("skips only an isolated timestamp marker beside actual transcript text",()=>{
 const d=response();
 const first=d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1]
  .itemSectionRenderer.contents[0].macroMarkersPanelItemViewModel.item.timelineItemViewModel;
 first.contentItems.push({transcriptSegmentViewModel:{
  style:"TIMELINE_VIEW_STYLE_MODERN_INLINE_TIMESTAMPS",timestamp:"0:00",
  timestampA11yLabel:"0:00",timestampUtf16Length:4,
  accessibilityHint:"Double tap to skip to this point in the video.",
  darkThemeColorPalette:{},lightThemeColorPalette:{}
 }});
 const parsed=parseModernPanelTranscript(d,context());
 assert.equal(parsed.snippets[0].text,"Intro.");
 assert.equal(parsed.browser_diagnostic.timestamp_only_items_skipped,1);
 assert.equal(parsed.browser_diagnostic.recognized_text_fragment_count,3);
});

test("does not mislabel unknown empty fragments as timestamp-only markers",()=>{
 const d=response();
 const rows=d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents;
 for(const item of rows){
  const part=item.macroMarkersPanelItemViewModel.item.timelineItemViewModel.contentItems[0].transcriptSegmentViewModel;
  part.simpleText="";
  part.debugMarker=true;
 }
 assert.throws(()=>parseModernPanelTranscript(d,context()),error=>{
  assert.equal(error.errorCode,"TRANSCRIPT_PANEL_INCOMPLETE");
  assert.equal(error.browserDiagnostic.timestamp_only_fragment_count,0);
  assert.equal(error.browserDiagnostic.empty_text_fragment_count,3);
  assert.equal(error.browserDiagnostic.empty_transcript_item_count,3);
  return true;
 });
});
