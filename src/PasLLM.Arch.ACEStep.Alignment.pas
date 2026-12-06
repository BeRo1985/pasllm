(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                        Version 2025-10-11-13-19-0000                       *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Arch.ACEStep.Alignment;
{$i PasLLM.inc}

interface

uses SysUtils,PasLLM.Types,PasLLM.Arch.ACEStep.DiT,PasLLM.Arch.ACEStep.Turbo.Sampler;

// A cross-attention head is identified by its decoder layer and its index within that layer.
type TPasLLMLyricHead=record
      Layer:TPasLLMInt32;
      Head:TPasLLMInt32;
     end;
     PPasLLMLyricHead=^TPasLLMLyricHead;

     // Heads whose attention contributes to the alignment score.
     TPasLLMLyricHeads=array of TPasLLMLyricHead;

     // Decode a single token ID into its original lyric bytes.
     TPasLLMLyricDecode=function(const aID:TPasLLMInt32):TPasLLMUTF8String of object;

     // Text of a token or lyric line with its first and last aligned times in seconds.
     TPasLLMLyricStamp=record
      Text:TPasLLMUTF8String;
      StartTime:TPasLLMDouble;
      EndTime:TPasLLMDouble;
     end;
     PPasLLMLyricStamp=^TPasLLMLyricStamp;

     // Timestamps in lyric order.
     TPasLLMLyricStamps=array of TPasLLMLyricStamp;

     // Token and line timings together with the formatted LRC lyrics, and the score of the alignment from 0 to 1:
     // high where the song sings its lyrics in their order, low where the path through the attention is degenerate.
     TPasLLMLyricResult=record
      TokenIDs:TPasLLMInt32DynamicArray;
      Tokens:TPasLLMLyricStamps;
      Sentences:TPasLLMLyricStamps;
      LRC:TPasLLMUTF8String;
      Score:TPasLLMDouble;
     end;

     // Align lyric tokens to audio frames using the decoder's cross-attention.
     { TPasLLMLyricAlignment }
     TPasLLMLyricAlignment=class
      private
       fDepth:TPasLLMInt32;
       fFirst:TPasLLMInt32;
       fTokens:TPasLLMInt32;
       fFrames:TPasLLMInt32;
       fHeads:TPasLLMLyricHeads;
       fDefaultHeads:boolean;
       fSelected:TPasLLMFloatDynamicArray;
       fLyrics:TPasLLMFloatDynamicArray;
       fTrace:TPasLLMTurboTrace;
       procedure Attention(const aLayer,aHeads,aRows,aKeys:TPasLLMInt32;const aWeights:TPasLLMFloatDynamicArray);
       procedure Emit(const aName:string;const aShape:array of TPasLLMInt64;const aData:TPasLLMFloatDynamicArray);
       function Consensus:TPasLLMFloatDynamicArray;
       function Warp(const aInput:TPasLLMFloatDynamicArray;out aTokens,aFrames:TPasLLMInt32DynamicArray;
                     const aTraced:boolean):TPasLLMInt32;
       procedure Timestamps(const aWeights:TPasLLMFloatDynamicArray;const aDuration:TPasLLMDouble;var aResult:TPasLLMLyricResult);
       function Score(const aResult:TPasLLMLyricResult):TPasLLMDouble;
      public
       constructor Create(const aHeads:TPasLLMLyricHeads=nil);
       destructor Destroy; override;
       function Align(const aModel:TPasLLMACEStepDiT;const aLatents,aNoise,aEncoder,aContext:TPasLLMFloatDynamicArray;
                      const aMask,aLyrics:TPasLLMInt32DynamicArray;const aLanguage:TPasLLMUTF8String;const aDecode:TPasLLMLyricDecode;
                      const aDuration:TPasLLMDouble;const aSteps:TPasLLMInt32=8;const aTrace:TPasLLMTurboTrace=nil):TPasLLMLyricResult;
     end;

implementation

uses Math,PasLLM.Arch.ACEStep.Condition.Layers;

{ TPasLLMLyricAlignment }

// Use the supplied head selection or the default selection for the Turbo decoder.
constructor TPasLLMLyricAlignment.Create(const aHeads:TPasLLMLyricHeads);
// Decoder layer and head indices for the Turbo alignment score.
const DefaultHeadCount=7;
      DefaultHeads:array[0..DefaultHeadCount-1] of TPasLLMLyricHead=
       (
        (Layer:2;Head:6),
        (Layer:3;Head:10),
        (Layer:3;Head:11),
        (Layer:4;Head:3),
        (Layer:5;Head:8),
        (Layer:5;Head:9),
        (Layer:6;Head:8)
       );
var Index:TPasLLMInt32;
begin

 inherited Create;

 fHeads:=copy(aHeads);
 fDefaultHeads:=length(fHeads)=0;

 // Copy the Turbo table only when the caller supplied no heads.
 if fDefaultHeads then begin
  SetLength(fHeads,length(DefaultHeads));
  for Index:=0 to length(fHeads)-1 do begin
   fHeads[Index]:=DefaultHeads[Index];
  end;
 end;

end;

// The managed head and attention arrays are finalized with the instance.
destructor TPasLLMLyricAlignment.Destroy;
begin
 inherited Destroy;
end;

// Send an intermediate tensor to the optional trace callback.
procedure TPasLLMLyricAlignment.Emit(const aName:string;const aShape:array of TPasLLMInt64;const aData:TPasLLMFloatDynamicArray);
begin
 if assigned(fTrace) then begin
  fTrace(aName,aShape,aData);
 end;
end;

// Collect the lyric portion of the cross-attention weights from one decoder layer.
procedure TPasLLMLyricAlignment.Attention(const aLayer,aHeads,aRows,aKeys:TPasLLMInt32;const aWeights:TPasLLMFloatDynamicArray);
var Head,Token,Frame,Index,Size,Offset:TPasLLMInt32;
    Slice:TPasLLMFloatDynamicArray;
    SelectedHead:PPasLLMLyricHead;
begin

 // Check that the lyric keys and audio frames fit in this layer's attention tensor.
 Size:=CondCount(fTokens,fFrames);
 if (aRows<>fFrames) or ((fFirst+fTokens)>aKeys) then begin
  raise EArgumentException.Create('Lyrics exceed the decoder attention dimensions');
 end;

 Emit(('decoder.layers.'+IntToStr(aLayer))+'.cross_attn.weights',[1,aHeads,aRows,aKeys],aWeights);

 // Reserve the layer trace on the first callback when tracing is enabled.
 SetLength(Slice,Size);

 if assigned(fTrace) and (aLayer=0) then begin
  SetLength(fLyrics,CondCount(fDepth*aHeads,Size));
 end;

 // Transpose frame-by-key attention into a token-by-frame plane for each head.
 for Head:=0 to aHeads-1 do begin

  for Token:=0 to fTokens-1 do begin
   for Frame:=0 to fFrames-1 do begin
    Slice[(Token*fFrames)+Frame]:=aWeights[((((Head*aRows)+Frame)*aKeys)+fFirst)+Token];
   end;
  end;

  // Retain every head for the trace and the selected heads for scoring.
  if assigned(fTrace) then begin
   Offset:=((aLayer*aHeads)+Head)*Size;
   Move(Slice[0],fLyrics[Offset],Size*SizeOf(TPasLLMFloat));
  end;

  for Index:=0 to length(fHeads)-1 do begin
   SelectedHead:=@fHeads[Index];
   if (SelectedHead^.Layer=aLayer) and (SelectedHead^.Head=Head) then begin
    Move(Slice[0],fSelected[Index*Size],Size*SizeOf(TPasLLMFloat));
   end;
  end;

 end;

 // The full lyric attention tensor is available after the last layer.
 if aLayer=(fDepth-1) then begin
  Emit('lyric_attention',[fDepth,aHeads,fTokens,fFrames],fLyrics);
 end;

end;

// Select the middle order statistic in place. Even lengths use the midpoint of the two middle values.
function Median(var aData:TPasLLMFloatDynamicArray;const aCount:TPasLLMInt32):TPasLLMFloat;

 // Partition the values in place until the target rank is known.
 function Select(const aTarget:TPasLLMInt32):TPasLLMFloat;
 var Left,Right,Low,High:TPasLLMInt32;
     Pivot,Temp:TPasLLMFloat;
     LowValue,HighValue:PPasLLMFloat;
 begin

  // Start with the entire prefix and pick a pivot inside the current range.
  Left:=0;
  Right:=aCount-1;

  while Left<Right do begin

   Low:=Left;
   High:=Right;
   Pivot:=aData[Left+((Right-Left) div 2)];

   // Exchange out-of-order pairs until the scans cross.
   repeat

    while aData[Low]<Pivot do begin
     inc(Low);
    end;

    while aData[High]>Pivot do begin
     dec(High);
    end;

    if Low<=High then begin

     LowValue:=@aData[Low];
     HighValue:=@aData[High];

     Temp:=LowValue^;
     LowValue^:=HighValue^;
     HighValue^:=Temp;

     inc(Low);
     dec(High);

    end;

   until Low>High;

   // Only the partition containing the target needs another pass.
   if aTarget<=High then begin
    Right:=High;
   end else if aTarget>=Low then begin
    Left:=Low;
   end else begin
    break;
   end;

  end;

  result:=aData[aTarget];

 end;

begin

 result:=Select(aCount div 2);

 if not odd(aCount) then begin
  result:=(result+Select((aCount div 2)-1))*0.5;
 end;

end;

// Combine the selected heads into one token-by-frame score matrix for dynamic time warping.
function TPasLLMLyricAlignment.Consensus:TPasLLMFloatDynamicArray;
var Values,Energy,Work,Rows,Columns:TPasLLMFloatDynamicArray;
    Head,Token,Frame,Index,Offset,First,Size:TPasLLMInt32;
    Value,Threshold:TPasLLMFloat;
    Mean,Variance,Scale:TPasLLMDouble;
    RowSum,ColumnSum,HeadValue,EnergyValue,Score:PPasLLMFloat;
begin

 // Size the scratch space for one row or column and the scores for all selected heads.
 Size:=CondCount(fTokens,fFrames);
 SetLength(Work,max(fFrames,fTokens));
 SetLength(Rows,fTokens);
 SetLength(Columns,fFrames);
 SetLength(Values,length(fSelected));

 Emit('selected_heads',[length(fHeads),fTokens,fFrames],fSelected);

 // Each head votes by the product of row-wise and column-wise softmax probabilities.
 for Head:=0 to length(fHeads)-1 do begin

  First:=Head*Size;
  FillChar(Columns[0],length(Columns)*SizeOf(TPasLLMFloat),#0);

  for Token:=0 to fTokens-1 do begin

   RowSum:=@Rows[Token];
   RowSum^:=0;

   for Frame:=0 to fFrames-1 do begin

    Index:=(First+(Token*fFrames))+Frame;
    Value:=exp(fSelected[Index]);
    Values[Index]:=Value;

    RowSum^:=RowSum^+Value;
    ColumnSum:=@Columns[Frame];
    ColumnSum^:=ColumnSum^+Value;

   end;

  end;

  // Suppress horizontal lines, then vertical lines, relative to their respective medians.
  for Token:=0 to fTokens-1 do begin

   Offset:=First+(Token*fFrames);

   for Frame:=0 to fFrames-1 do begin
    HeadValue:=@Values[Offset+Frame];
    Value:=HeadValue^;
    HeadValue^:=(Value/Rows[Token])*(Value/Columns[Frame]);
    Work[Frame]:=HeadValue^;
   end;

   // Subtract the row threshold from each score, keeping only positive residuals.
   Threshold:=2*Median(Work,fFrames);
   for Frame:=0 to fFrames-1 do begin
    HeadValue:=@Values[Offset+Frame];
    HeadValue^:=max(0,HeadValue^-Threshold);
   end;

  end;

  // Apply the column threshold to the residuals and square the surviving scores.
  for Frame:=0 to fFrames-1 do begin

   for Token:=0 to fTokens-1 do begin
    Work[Token]:=Values[(First+(Token*fFrames))+Frame];
   end;

   Threshold:=2*Median(Work,fTokens);

   for Token:=0 to fTokens-1 do begin
    HeadValue:=@Values[(First+(Token*fFrames))+Frame];
    Value:=max(0,HeadValue^-Threshold);
    HeadValue^:=Value*Value;
   end;

  end;

 end;

 // Sharpened energy supplies confidence. Normalize across all heads before averaging their scores.
 result:=nil;
 SetLength(result,Size);
 SetLength(Energy,Size);

 Mean:=0;
 for Index:=0 to length(Values)-1 do begin
  Mean:=Mean+Values[Index];
 end;

 Mean:=Mean/length(Values);

 // Measure variance around the global mean to give each head the same normalization scale.
 Variance:=0;
 for Index:=0 to length(Values)-1 do begin
  Variance:=Variance+sqr(Values[Index]-Mean);
 end;

 Scale:=1.0/(sqrt(Variance/length(Values))+1e-9);

 // Sum raw energy and normalized scores at the same token and frame across heads.
 for Index:=0 to length(Values)-1 do begin

  Offset:=Index mod Size;
  Value:=Values[Index];

  EnergyValue:=@Energy[Offset];
  Score:=@result[Offset];
  EnergyValue^:=EnergyValue^+Value;
  Score^:=Score^+((Value-Mean)*Scale);

 end;

 // Average both matrices over the heads.
 for Index:=0 to Size-1 do begin
  EnergyValue:=@Energy[Index];
  Score:=@result[Index];
  EnergyValue^:=EnergyValue^/length(fHeads);
  Score^:=Score^/length(fHeads);
 end;

 Emit('energy_matrix',[fTokens,fFrames],Energy);
 Emit('calc_matrix',[fTokens,fFrames],result);

end;

// The minimum-cost path through a token-by-frame cost matrix by dynamic time warping, in time order: the token and
// the frame of each step, the count of the steps as the result. aTraced sends the accumulated cost to the trace.
function TPasLLMLyricAlignment.Warp(const aInput:TPasLLMFloatDynamicArray;out aTokens,aFrames:TPasLLMInt32DynamicArray;
                                    const aTraced:boolean):TPasLLMInt32;
var Cost:TPasLLMFloatDynamicArray;
    Trace:TPasLLMUInt8DynamicArray;
    TokenPath,FramePath:TPasLLMInt32DynamicArray;
    Token,Frame,Index,Offset,Count:TPasLLMInt32;
    Direction:TPasLLMUInt8;
    Diagonal,Top,Left,Best:TPasLLMFloat;
begin

 SetLength(Cost,length(aInput));
 SetLength(Trace,length(aInput));

 // Accumulate cost in FP32. Exact ties follow the left predecessor as in the model alignment.
 for Frame:=0 to fFrames-1 do begin
  for Token:=0 to fTokens-1 do begin

   Offset:=(Token*fFrames)+Frame;
   Diagonal:=Infinity;
   Top:=Infinity;
   Left:=Infinity;

   if (Token=0) and (Frame=0) then begin
    Diagonal:=0;
   end else if (Token>0) and (Frame>0) then begin
    Diagonal:=Cost[(Offset-fFrames)-1];
   end;

   if Token>0 then begin
    Top:=Cost[Offset-fFrames];
   end;

   if Frame>0 then begin
    Left:=Cost[Offset-1];
   end;

   // Store the direction of the winning predecessor for the return path.
   if (Diagonal<Top) and (Diagonal<Left) then begin
    Best:=Diagonal;
    Trace[Offset]:=0;
   end else if (Top<Diagonal) and (Top<Left) then begin
    Best:=Top;
    Trace[Offset]:=1;
   end else begin
    Best:=Left;
    Trace[Offset]:=2;
   end;

   Cost[Offset]:=aInput[Offset]+Best;

  end;
 end;

 if aTraced then begin
  Emit('dtw.cost',[fTokens,fFrames],Cost);
 end;

 // Recover the path in reverse.
 SetLength(FramePath,fTokens+fFrames);
 SetLength(TokenPath,length(FramePath));

 Token:=fTokens-1;
 Frame:=fFrames-1;
 Count:=0;

 while (Token>=0) and (Frame>=0) do begin

  Offset:=(Token*fFrames)+Frame;
  TokenPath[Count]:=Token;
  FramePath[Count]:=Frame;
  inc(Count);

  Direction:=Trace[Offset];
  if Direction<>2 then begin
   dec(Token);
  end;

  if Direction<>1 then begin
   dec(Frame);
  end;

 end;

 // Turn the path around into time order.
 SetLength(aTokens,Count);
 SetLength(aFrames,Count);

 for Index:=0 to Count-1 do begin
  Offset:=(Count-1)-Index;
  aTokens[Index]:=TokenPath[Offset];
  aFrames[Index]:=FramePath[Offset];
 end;

 result:=Count;

end;

// Follow the minimum-cost alignment path to assign times to tokens and lyric lines.
procedure TPasLLMLyricAlignment.Timestamps(const aWeights:TPasLLMFloatDynamicArray;const aDuration:TPasLLMDouble;var aResult:TPasLLMLyricResult);
var Input,Path,Times,IDs:TPasLLMFloatDynamicArray;
    TokenPath,FramePath:TPasLLMInt32DynamicArray;
    Token,Frame,Index,Count,First,SentenceCount,Centiseconds:TPasLLMInt32;
    Text:TPasLLMUTF8String;
    Stamp:TPasLLMLyricStamp;
    TokenStamp,SentenceStamp:PPasLLMLyricStamp;
    TimeTag:string;
begin

 // Negate the attention scores so the strongest alignment has the lowest cost.
 SetLength(Input,length(aWeights));

 for Index:=0 to length(Input)-1 do begin
  Input[Index]:=-aWeights[Index];
 end;

 Emit('dtw.input',[fTokens,fFrames],Input);

 Count:=Warp(Input,TokenPath,FramePath,true);

 // Read the path in time order to find the first and last frame of each token, and convert frame indices to seconds.
 SetLength(Path,2*Count);

 for Index:=0 to Count-1 do begin

  Token:=TokenPath[Index];
  Frame:=FramePath[Index];

  Path[Index]:=Token;
  Path[Count+Index]:=Frame;

  TokenStamp:=@aResult.Tokens[Token];
  if (Index=0) or (Token<>TokenPath[Index-1]) then begin
   TokenStamp^.StartTime:=(Frame*aDuration)/fFrames;
  end;
  TokenStamp^.EndTime:=(Frame*aDuration)/fFrames;

 end;

 Emit('dtw.path',[2,Count],Path);

 // Join complete UTF-8 byte sequences at line breaks, retaining the timestamps for the individual IDs.
 SetLength(Times,2*fTokens);
 SetLength(IDs,fTokens);
 SetLength(aResult.Sentences,fTokens);

 Text:='';
 First:=0;
 SentenceCount:=0;

 for Token:=0 to fTokens-1 do begin

  TokenStamp:=@aResult.Tokens[Token];
  Times[Token*2]:=TokenStamp^.StartTime;
  Times[(Token*2)+1]:=TokenStamp^.EndTime;
  IDs[Token]:=aResult.TokenIDs[Token];
  Text:=Text+TokenStamp^.Text;

  // Close the line at a newline or at the last token of the song.
  if (Pos(#10,TokenStamp^.Text)>0) or (Token=(fTokens-1)) then begin

   Stamp.Text:=Trim(Text);

   if length(Stamp.Text)>0 then begin

    Stamp.StartTime:=round(aResult.Tokens[First].StartTime*1000)/1000;
    Stamp.EndTime:=round(TokenStamp^.EndTime*1000)/1000;

    aResult.Sentences[SentenceCount]:=Stamp;
    inc(SentenceCount);

    // LRC uses minutes, seconds and hundredths of a second.
    Centiseconds:=round(Stamp.StartTime*100);

    if length(aResult.LRC)>0 then begin
     aResult.LRC:=aResult.LRC+#10;
    end;

    TimeTag:=Format('[%.2d:%.2d.%.2d]',[Centiseconds div 6000,(Centiseconds div 100) mod 60,Centiseconds mod 100]);
    aResult.LRC:=(aResult.LRC+TimeTag)+Stamp.Text;

   end;

   First:=Token+1;
   Text:='';

  end;

 end;

 // Emit the token times and pack just the completed lines into the sentence time matrix.
 Emit('token_ids',[fTokens],IDs);
 Emit('token_timestamps',[fTokens,2],Times);

 SetLength(aResult.Sentences,SentenceCount);
 SetLength(Times,2*SentenceCount);

 for Index:=0 to SentenceCount-1 do begin
  SentenceStamp:=@aResult.Sentences[Index];
  Times[Index*2]:=SentenceStamp^.StartTime;
  Times[(Index*2)+1]:=SentenceStamp^.EndTime;
 end;

 Emit('sentence_timestamps',[SentenceCount,2],Times);

end;

// The score of the alignment as the model's scorer computes it from the same selected heads: their mean normalized
// to 0..1 is the energy, its square the cost of a path of its own. Coverage counts the lyric rows that reach some
// energy, monotonicity the following rows whose centroid does not fall back by more than a few frames, confidence is
// the mean energy along the path; the score is coverage squared times monotonicity squared times confidence.
function TPasLLMLyricAlignment.Score(const aResult:TPasLLMLyricResult):TPasLLMDouble;
// The energy a lyric row has to exceed to count as covered.
const CoverageThreshold=0.1;
      // The energy a frame needs to weigh in the centroid of its row.
      CentroidThreshold=0.01;
      // The frames a centroid may fall back behind the one before it and still count as monotonic.
      OverlapFrames=9.0;
var Energy,Input:TPasLLMFloatDynamicArray;
    TokenPath,FramePath:TPasLLMInt32DynamicArray;
    Lyric:array of boolean;
    Head,Token,Frame,Index,Size,Count,Rows,Covered,Pairs,Rising:TPasLLMInt32;
    Value,Minimum,Maximum:TPasLLMFloat;
    RowMaximum,Weights,Moments,Centroid,Previous,Coverage,Monotonicity,Confidence:TPasLLMDouble;
    InBracket,HasPrevious:boolean;
    Text:TPasLLMUTF8String;
begin

 // Average the selected heads and normalize the mean between its minimum and maximum.
 Size:=CondCount(fTokens,fFrames);
 SetLength(Energy,Size);
 for Index:=0 to Size-1 do begin
  Value:=0;
  for Head:=0 to length(fHeads)-1 do begin
   Value:=Value+fSelected[(Head*Size)+Index];
  end;
  Energy[Index]:=Value/length(fHeads);
 end;

 Minimum:=Energy[0];
 Maximum:=Energy[0];
 for Index:=1 to Size-1 do begin
  Minimum:=Min(Minimum,Energy[Index]);
  Maximum:=Max(Maximum,Energy[Index]);
 end;

 for Index:=0 to Size-1 do begin
  if (Maximum-Minimum)>1e-9 then begin
   Energy[Index]:=(Energy[Index]-Minimum)/(Maximum-Minimum);
  end else begin
   Energy[Index]:=0;
  end;
 end;

 Emit('score.energy',[fTokens,fFrames],Energy);

 // The path of the score follows the squared energy.
 SetLength(Input,Size);
 for Index:=0 to Size-1 do begin
  Input[Index]:=-(Energy[Index]*Energy[Index]);
 end;

 Count:=Warp(Input,TokenPath,FramePath,false);

 // Tokens within square brackets are structure tags, not sung lyrics.
 SetLength(Lyric,fTokens);
 InBracket:=false;
 for Token:=0 to fTokens-1 do begin
  Text:=aResult.Tokens[Token].Text;
  if Pos('[',Text)>0 then begin
   InBracket:=true;
  end;
  Lyric[Token]:=not InBracket;
  if Pos(']',Text)>0 then begin
   InBracket:=false;
   Lyric[Token]:=false;
  end;
 end;

 // Coverage and monotonicity over the lyric rows.
 Rows:=0;
 Covered:=0;
 Pairs:=0;
 Rising:=0;
 Previous:=0;
 HasPrevious:=false;

 for Token:=0 to fTokens-1 do begin

  if not Lyric[Token] then begin
   continue;
  end;
  inc(Rows);

  RowMaximum:=0;
  Weights:=0;
  Moments:=0;
  for Frame:=0 to fFrames-1 do begin
   Value:=Energy[(Token*fFrames)+Frame];
   RowMaximum:=Max(RowMaximum,Value);
   if Value>CentroidThreshold then begin
    Weights:=Weights+Value;
    Moments:=Moments+(Value*Frame);
   end;
  end;

  if RowMaximum>CoverageThreshold then begin
   inc(Covered);
  end;

  // A row without any energy above the threshold has no centroid and leaves the sequence.
  if Weights>1e-9 then begin
   Centroid:=Moments/Weights;
   if HasPrevious then begin
    inc(Pairs);
    if Centroid>=(Previous-OverlapFrames) then begin
     inc(Rising);
    end;
   end;
   Previous:=Centroid;
   HasPrevious:=true;
  end;

 end;

 if Rows>0 then begin
  Coverage:=Covered/Rows;
 end else begin
  Coverage:=1.0;
 end;

 if Pairs>0 then begin
  Monotonicity:=Rising/Pairs;
 end else begin
  Monotonicity:=1.0;
 end;

 // Confidence as the mean energy along the path, every step weighed alike.
 Confidence:=0;
 if Count>0 then begin
  for Index:=0 to Count-1 do begin
   Confidence:=Confidence+Energy[(TokenPath[Index]*fFrames)+FramePath[Index]];
  end;
  Confidence:=Confidence/Count;
 end;

 result:=Min(Max(sqr(Coverage)*sqr(Monotonicity)*Confidence,0.0),1.0);
 result:=round(result*10000)/10000;

end;

// Replay the final diffusion step and align the lyric tokens to its captured attention.
function TPasLLMLyricAlignment.Align(const aModel:TPasLLMACEStepDiT;const aLatents,aNoise,aEncoder,aContext:TPasLLMFloatDynamicArray;
                                     const aMask,aLyrics:TPasLLMInt32DynamicArray;const aLanguage:TPasLLMUTF8String;const aDecode:TPasLLMLyricDecode;
                                     const aDuration:TPasLLMDouble;const aSteps:TPasLLMInt32;const aTrace:TPasLLMTurboTrace):TPasLLMLyricResult;
var Index,Last,Heads:TPasLLMInt32;
    LatentCount:TPasLLMSizeInt;
    SelectedHead:PPasLLMLyricHead;
    Time:TPasLLMFloat;
    State:TPasLLMFloatDynamicArray;
    Header,Text:TPasLLMUTF8String;
begin

 // Check the callback, diffusion parameters and latent shape before accessing the decoder.
 result:=Default(TPasLLMLyricResult);
 LatentCount:=length(aLatents);

 if (((not assigned(aModel)) or (not assigned(aDecode))) or ((aSteps<1) or (aDuration<=0))) or
    (((length(aNoise)<>LatentCount) or (LatentCount=0)) or ((LatentCount mod 64)<>0)) then begin
  raise EArgumentException.Create('Invalid lyric alignment inputs');
 end;

 // Check the head selection against the layer and head counts of this decoder.
 fDepth:=aModel.Depth;
 Heads:=16;

 if fDepth=32 then begin

  if fDefaultHeads then begin
   raise EArgumentException.Create('XL lyric alignment requires the head selection from its checkpoint configuration');
  end;

  Heads:=32;

 end;

 for Index:=0 to length(fHeads)-1 do begin
  SelectedHead:=@fHeads[Index];
  if ((SelectedHead^.Layer<0) or (SelectedHead^.Layer>=fDepth)) or
     ((SelectedHead^.Head<0) or (SelectedHead^.Head>=Heads)) then begin
   raise EArgumentException.Create('Lyric alignment head is outside the decoder');
  end;
 end;

 // Locate the end of the actual tokenized language header and the first end-of-text marker.
 Header:=('# Languages'#10+aLanguage)+#10#10'# Lyric'#10;
 Text:='';
 fFirst:=0;

 while (fFirst<length(aLyrics)) and (length(Text)<length(Header)) do begin
  Text:=Text+aDecode(aLyrics[fFirst]);
  inc(fFirst);
 end;

 if Text<>Header then begin
  raise EArgumentException.Create('Lyric language header does not match the tokenizer');
 end;

 // The first end-of-text marker terminates the lyric span.
 Last:=fFirst;
 while (Last<length(aLyrics)) and (aLyrics[Last]<>151643) do begin
  inc(Last);
 end;

 fTokens:=Last-fFirst;
 if fTokens<1 then begin
  raise EArgumentException.Create('No lyric tokens for alignment');
 end;

 // Keep each token's bytes so line breaks can be recovered after alignment.
 result.TokenIDs:=copy(aLyrics,fFirst,fTokens);
 SetLength(result.Tokens,fTokens);

 for Index:=0 to fTokens-1 do begin
  result.Tokens[Index].Text:=aDecode(result.TokenIDs[Index]);
 end;

 // Replay the last diffusion time and capture the decoder's cross-attention in the same pass.
 fFrames:=((LatentCount div 64)+1) div 2;
 SetLength(fSelected,CondCount(length(fHeads),CondCount(fTokens,fFrames)));
 SetLength(State,LatentCount);

 Time:=1.0/aSteps;
 for Index:=0 to length(State)-1 do begin
  State[Index]:=(Time*aNoise[Index])+((1.0-Time)*aLatents[Index]);
 end;

 // Collect the selected heads during the forward pass, then trace the alignment path.
 fTrace:=aTrace;
 try

  Emit('xt',[1,length(State) div 64,64],State);
  Emit('t',[1],[Time]);

  aModel.Forward(State,aContext,aEncoder,aMask,Time,nil,Attention);
  Timestamps(Consensus,aDuration,result);
  result.Score:=Score(result);

 finally
  fTrace:=nil;
  fSelected:=nil;
  fLyrics:=nil;
 end;

end;

end.
