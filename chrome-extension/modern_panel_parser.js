(function(root) {
"use strict";
const MAX_SEGMENTS=100000,MAX_CHARACTERS=1500000;
function fail(code,message,diagnostic={}) {
 const error=new Error(message);error.errorCode=code;error.browserDiagnostic=diagnostic;throw error;
}
function textOf(value,depth=0) {
 if(typeof value==="string")return value.trim();
 if(!value||typeof value!=="object"||depth>6)return "";
 // YouTube has emitted simpleText, content and text containers across
 // renderer generations. An empty simpleText must not mask a populated sibling.
 for(const key of ["simpleText","content","text"]) {
  if(!Object.prototype.hasOwnProperty.call(value,key))continue;
  const candidate=textOf(value[key],depth+1);
  if(candidate)return candidate;
 }
 if(Array.isArray(value.runs)) {
  const pieces=value.runs.map(run=>{
   if(typeof run?.text==="string")return run.text;
   return textOf(run?.text,depth+1);
  });
  if(pieces.every(x=>typeof x==="string"))return pieces.join("").trim();
 }
 return "";
}
function keysOf(value) {
 return value&&typeof value==="object"&&!Array.isArray(value)
  ?Object.keys(value).sort().slice(0,20):[];
}
function shapeOf(value) {
 if(value===null)return {type:"null"};
 if(Array.isArray(value))return {type:"array",length:value.length};
 if(typeof value==="string")return {type:"string",length:value.length,non_empty:value.trim().length>0};
 if(typeof value==="object")return {type:"object",keys:keysOf(value)};
 return {type:typeof value};
}
function fieldShapesOf(value) {
 return ["simpleText","content","text","runs","timestamp","style","accessibilityHint"]
  .filter(key=>Object.prototype.hasOwnProperty.call(value||{},key))
  .map(field=>({field,shape:shapeOf(value[field])}));
}
const TIMESTAMP_ONLY_MARKER_FIELDS=new Set([
 "accessibilityHint","darkThemeColorPalette","lightThemeColorPalette",
 "style","timestamp","timestampA11yLabel","timestampUtf16Length"
]);
function isTimestampOnlyFragment(part,label,value) {
 if(value||part.style!=="TIMELINE_VIEW_STYLE_MODERN_INLINE_TIMESTAMPS")return false;
 if(textOf(part.timestamp)!==label||!textOf(part.accessibilityHint))return false;
 return Object.keys(part).every(key=>TIMESTAMP_ONLY_MARKER_FIELDS.has(key));
}
function clock(value) {
 const m=textOf(value).match(/^(\d+):([0-5]\d)(?::([0-5]\d))?$/);
 if(!m)return null;
 const a=Number(m[1]),b=Number(m[2]),c=m[3]===undefined?null:Number(m[3]);
 const n=c===null?a*60+b:a*3600+b*60+c;
 return Number.isSafeInteger(n)?n:null;
}
function normKind(value) {
 const k=String(value||"").trim().toLowerCase();
 if(["asr","automatic"].includes(k))return "generated";
 if(["standard","manual"].includes(k))return "manual";
 return null;
}
function hasContinuation(items) {
 const stack=[items],seen=new Set();let visited=0;
 while(stack.length&&visited<200000) {
  const node=stack.pop();
  if(!node||typeof node!=="object"||seen.has(node))continue;
  seen.add(node);visited++;
  if(Array.isArray(node)){for(const child of node)stack.push(child);continue;}
  if(Object.prototype.hasOwnProperty.call(node,"continuationItemRenderer")||
     Object.prototype.hasOwnProperty.call(node,"continuationItemViewModel"))return true;
  for(const v of Object.values(node))if(v&&typeof v==="object")stack.push(v);
 }
 return visited>=200000;
}
function parseModernPanelTranscript(response,context) {
 if(!response||typeof response!=="object"||!context)fail("TRANSCRIPT_PANEL_PARSE_FAILED","Modern panel response or parse context is missing.");
 const expected=String(context.expected_video_id||""),selected=String(context.selected_video_id||"");
 const requested=context.requested_track||{},requestedId=String(requested.vss_id||"");
 const selectedId=context.selected_track_vss_id||null;
 const language=String(requested.language_code||"").toLowerCase().split("-",1)[0];
 const kind=requested.kind==="asr"?"generated":"manual";
 if(!expected||selected!==expected)fail("TRANSCRIPT_PANEL_VIDEO_MISMATCH","Modern panel response belongs to another video.",{expected_video_id:expected||null,selected_video_id:selected||null});
 if(!requestedId||(selectedId&&selectedId!==requestedId))fail("TRANSCRIPT_PANEL_TRACK_MISMATCH","Modern panel response selected another caption track.",{requested_track_vss_id:requestedId||null,selected_track_vss_id:selectedId});
 const evidence=Array.isArray(context.selected_track_evidence)?context.selected_track_evidence:[];
 const matching=evidence.filter(x=>String(x&&x.language_code||"").toLowerCase().split("-",1)[0]===language&&normKind(x&&x.track_kind)===kind);
 if(evidence.length>0&&matching.length!==1)fail("TRANSCRIPT_PANEL_TRACK_MISMATCH","Panel-owned selected-track evidence is ambiguous or conflicting.",{selected_track_evidence_count:evidence.length,matching_track_evidence_count:matching.length});
 const metadataProven=context.selected_track_metadata_proven===true&&matching.length===1;
 const list=response.content&&response.content.engagementPanelSectionListRenderer&&response.content.engagementPanelSectionListRenderer.content&&response.content.engagementPanelSectionListRenderer.content.sectionListRenderer;
 if(!list||!Array.isArray(list.contents))fail("TRANSCRIPT_PANEL_PARSE_FAILED","Modern panel section list is missing.",{reason:"modern_panel_section_list_missing"});
 if(hasContinuation(list.contents))fail("TRANSCRIPT_PANEL_INCOMPLETE","Modern panel response still contains continuation items.",{reason:"modern_panel_continuation_present"});
 const duration=Number(context.video_duration_seconds||0);
 if(!Number.isFinite(duration)||duration<=0)fail("TRANSCRIPT_PANEL_DURATION_UNKNOWN","Player duration is unavailable for panel coverage verification.");
 const snippets=[];let prev=-1,chars=0,chapters=0,timestampOnly=0,maxSeekDelta=0;
 let itemSectionCount=0,rowCount=0,timelineItemCount=0,contentItemCount=0;
 let transcriptFragmentCount=0,recognizedTextFragmentCount=0,emptyTextFragmentCount=0;
 let emptyTranscriptItemCount=0;
 const sampleTimelineShapes=[],sampleSegmentShapes=[];
 for(let si=0;si<list.contents.length;si++) {
  const wrapper=list.contents[si]&&list.contents[si].itemSectionRenderer;
  if(!wrapper||typeof wrapper!=="object")fail("TRANSCRIPT_PANEL_PARSE_FAILED","Modern panel contains an unknown section.",{section_index:si});
  itemSectionCount++;
  const rows=Array.isArray(wrapper.contents)?wrapper.contents:[];
  rowCount+=rows.length;
  const header=wrapper.header&&wrapper.header.macroMarkersPanelItemViewModel&&wrapper.header.macroMarkersPanelItemViewModel.item;
  if(rows.length===0&&header&&header.timelineChapterViewModel){chapters++;continue;}
  if(!Array.isArray(wrapper.contents))fail("TRANSCRIPT_PANEL_PARSE_FAILED","Modern panel section items are missing.",{section_index:si});
  for(let ri=0;ri<rows.length;ri++) {
   const marker=rows[ri]&&rows[ri].macroMarkersPanelItemViewModel;
   if(!marker||!marker.item||typeof marker.item!=="object")fail("TRANSCRIPT_PANEL_PARSE_FAILED","Unknown modern transcript item.",{section_index:si,item_index:ri});
   const item=marker.item;
   if(item.timelineChapterViewModel){chapters++;continue;}
   const timeline=item.timelineItemViewModel;
   if(!timeline||typeof timeline!=="object")fail("TRANSCRIPT_PANEL_PARSE_FAILED","Modern item has no timeline model.",{section_index:si,item_index:ri});
   timelineItemCount++;
   if(sampleTimelineShapes.length<3)sampleTimelineShapes.push({
    keys:keysOf(timeline),timestamp_shape:shapeOf(timeline.timestamp)
   });
   const label=textOf(timeline.timestamp),start=clock(label);
   if(start===null||start<prev)fail("TRANSCRIPT_PANEL_PARSE_FAILED","Item-owned timestamp is invalid or out of order.",{section_index:si,item_index:ri,start_seconds:start,previous_start_seconds:prev});
   const endpoint=timeline.onTap&&timeline.onTap.innertubeCommand&&timeline.onTap.innertubeCommand.watchEndpoint;
   const rawSeek=endpoint&&endpoint.startTimeSeconds;
   if(rawSeek!==undefined&&rawSeek!==null) {
    const seek=typeof rawSeek==="number"&&Number.isSafeInteger(rawSeek)?rawSeek:
     (typeof rawSeek==="string"&&/^\d+$/.test(rawSeek)?Number(rawSeek):null);
    if(seek===null||!Number.isSafeInteger(seek))fail("TRANSCRIPT_PANEL_PARSE_FAILED","Item seek timestamp is invalid.",{section_index:si,item_index:ri});
    const delta=Math.abs(start-seek);maxSeekDelta=Math.max(maxSeekDelta,delta);
    if(delta>1)fail("TRANSCRIPT_PANEL_TIMING_MISMATCH","Item timestamp and seek command differ by more than one second.",{section_index:si,item_index:ri,item_timestamp_seconds:start,seek_start_time_seconds:seek,delta_seconds:delta});
   }
   if(!Array.isArray(timeline.contentItems)||timeline.contentItems.length===0)fail("TRANSCRIPT_PANEL_PARSE_FAILED","Modern item contains no text fragments.",{section_index:si,item_index:ri});
   const parts=[];
   contentItemCount+=timeline.contentItems.length;
   for(const child of timeline.contentItems) {
    const part=child&&child.transcriptSegmentViewModel;
    if(!part||typeof part!=="object")fail("TRANSCRIPT_PANEL_PARSE_FAILED","Unknown transcript content fragment.",{section_index:si,item_index:ri});
    transcriptFragmentCount++;
    if(sampleSegmentShapes.length<3)sampleSegmentShapes.push({
     wrapper_keys:keysOf(child),segment_keys:keysOf(part),field_shapes:fieldShapesOf(part)
    });
    const value=textOf(part);
    if(value===label||isTimestampOnlyFragment(part,label,value)){timestampOnly++;continue;}
    if(value){parts.push(value);recognizedTextFragmentCount++;}
    else emptyTextFragmentCount++;
   }
   const text=parts.join(" ").replace(/\s+/g," ").trim();
   if(!text){emptyTranscriptItemCount++;continue;}
   chars+=text.length;
   if(chars>MAX_CHARACTERS)fail("CAPTION_LIMIT_EXCEEDED","Modern panel transcript exceeds character limit.",{total_characters:chars});
   snippets.push({text,start,duration:0});
   if(snippets.length>MAX_SEGMENTS)fail("CAPTION_LIMIT_EXCEEDED","Modern panel transcript exceeds segment limit.",{segment_count:snippets.length});
   prev=start;
  }
 }
 if(!snippets.length)fail("TRANSCRIPT_PANEL_INCOMPLETE","Modern panel returned no timestamped transcript text.",{
  reason:"modern_panel_no_usable_transcript_text",
  section_count:list.contents.length,item_section_count:itemSectionCount,row_count:rowCount,
  chapter_headers_skipped:chapters,timeline_item_count:timelineItemCount,
  content_item_count:contentItemCount,transcript_fragment_count:transcriptFragmentCount,
  recognized_text_fragment_count:recognizedTextFragmentCount,
  empty_text_fragment_count:emptyTextFragmentCount,
  empty_transcript_item_count:emptyTranscriptItemCount,
  timestamp_only_fragment_count:timestampOnly,
  sample_timeline_shapes:sampleTimelineShapes,
  sample_segment_shapes:sampleSegmentShapes
 });
 const coverage=snippets[snippets.length-1].start/duration;
 if(coverage<0.95)fail("TRANSCRIPT_PANEL_INCOMPLETE","Modern panel transcript covers less than 95% of player timeline.",{final_coverage:coverage,required_coverage:0.95,segment_count:snippets.length});
 return {snippets,browser_diagnostic:{
  panel_parser:"service_worker_modern_panel_parser_v3",
  timestamp_source:"timelineItemViewModel.timestamp",
  seek_timestamp_cross_check:"within_1_second_when_present",
  selected_video_id:selected,
  selected_track_vss_id:selectedId,
  track_identity_source:metadataProven?"modern_panel_selected_language_and_kind":"exact_player_timedtext_content_witness_required",
  selected_track_metadata_proven:metadataProven,
  segment_count:snippets.length,chapter_headers_skipped:chapters,
  timestamp_only_items_skipped:timestampOnly,maximum_seek_delta_seconds:maxSeekDelta,
  section_count:list.contents.length,item_section_count:itemSectionCount,row_count:rowCount,
  timeline_item_count:timelineItemCount,content_item_count:contentItemCount,
  transcript_fragment_count:transcriptFragmentCount,
  recognized_text_fragment_count:recognizedTextFragmentCount,
  empty_text_fragment_count:emptyTextFragmentCount,
  empty_transcript_item_count:emptyTranscriptItemCount,
  final_coverage:coverage,required_coverage:0.95
 }};
}
const api=Object.freeze({parseModernPanelTranscript});
root.YouTubeAIModernPanelParser=api;
if(typeof module!=="undefined"&&module.exports)module.exports=api;
})(globalThis);
