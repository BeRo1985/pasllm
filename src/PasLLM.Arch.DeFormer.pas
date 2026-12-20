(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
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
unit PasLLM.Arch.DeFormer;
{$i PasLLM.inc}

// DeFormer separates stereo recordings into twelve instrument families. The encoder splits frequency
// bands, joint attention exchanges information across sources and each selected source has its own readout.
interface

uses SysUtils,PasMP,PasLLM.Types,PasLLM.Audio,PasLLM.Backend.GPU,
     PasLLM.Arch.DeFormer.Weights,PasLLM.Arch.DeFormer.Layers;

// The ordinal order is the order of the learned embeddings and output projections.
type TPasLLMDeFormerSource=(Drums,Bass,Vocals,Piano,AcousticGuitar,ElectricGuitar,Wind,
                            PitchedPercussion,Keys,Sitar,SFX,Strings);
     // A subset limits only the decoder. All slots participate in separation.
     TPasLLMDeFormerSelection=set of TPasLLMDeFormerSource;
     // Each slot has a stable name for file output and numerical traces.
     TPasLLMDeFormerNames=array[TPasLLMDeFormerSource] of string;
     // Each selected stem has two planar channels at the original rate and frame count.
     TPasLLMDeFormerStems=array[TPasLLMDeFormerSource] of TPasLLMAudioSamples;
     // The trace exposes transient channel-last tensors for numerical comparisons.
     TPasLLMDeFormerTrace=procedure(const aName:string;const aValues:TPasLLMFloatDynamicArray) of object;
     // A completed window covers the input up to the reported frame at the model rate.
     TPasLLMDeFormerProgress=procedure(const aCompleted,aTotal:TPasLLMSizeInt) of object;

// The analysis grid spans four seconds plus right padding to the next hop.
const DeFormerSampleRate=44100;
      DeFormerSamples=176400;
      DeFormerFrames=174;
      DeFormerAll=[TPasLLMDeFormerSource.Drums..TPasLLMDeFormerSource.Strings];
      DeFormerNames:TPasLLMDeFormerNames=(
       'drums',
       'bass',
       'vocals',
       'piano',
       'ac_guitar',
       'e_guitar',
       'wind',
       'pitched_perc',
       'keys',
       'sitar',
       'sfx',
       'strings'
      );

// A band keeps its two offsets, lengths and left padding for the matching decoder stage.
type TPasLLMDeFormerBand=record
      First:TPasLLMInt32;
      Count:TPasLLMInt32;
      Start:TPasLLMInt32;
      Bins:TPasLLMInt32;
      Stride:TPasLLMInt32;
      Kernel:TPasLLMInt32;
      Padding:TPasLLMInt32;
     end;
     PPasLLMDeFormerBand=^TPasLLMDeFormerBand;
     // Bands are ordered from low to high frequencies.
     TPasLLMDeFormerBands=array[0..DeFormerBands-1] of TPasLLMDeFormerBand;

     // Each encoder level retains the pre-merge features used by all source decoders.
     TPasLLMDeFormerLevel=record
      Bands:TPasLLMDeFormerBands;
      Inputs:TPasLLMInt32;
      Outputs:TPasLLMInt32;
      Skip:TPasLLMFloatDynamicArray;
     end;
     PPasLLMDeFormerLevel=^TPasLLMDeFormerLevel;
     // The paper models add a third level.
     TPasLLMDeFormerLevels=array of TPasLLMDeFormerLevel;

     // One instance reuses its checkpoint and device buffers across songs.
     { TPasLLMDeFormer }
     TPasLLMDeFormer=class
      private
       fLayers:TPasLLMDeFormerLayers;
       fLevels:TPasLLMDeFormerLevels;
       fTrace:TPasLLMDeFormerTrace;
       fProgress:TPasLLMDeFormerProgress;
       // The trace callback receives a borrowed array.
       procedure Trace(const aName:string;const aData:TPasLLMFloatDynamicArray);
       // The gates operate independently on the time axis of each frequency bin.
       procedure Gate(const aName:string;var aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32);
       // A convolution panel spans at most a few frequency rows.
       function Convolve(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                         const aBand:TPasLLMDeFormerBand;const aIn,aOut,aTime:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // The encoder retains each skip before merging its three bands.
       function Encode(const aInput:TPasLLMFloatDynamicArray;const aLevel:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // The alternating attention axes share one slot tensor.
       function DeMix(const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
       // Joint attention combines the current stream with the corresponding encoder skip.
       function Fuse(const aName:string;const aInput,aSkip:TPasLLMFloatDynamicArray;
                     const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // Per-band transposed convolutions restore the original frequency ranges.
       function Upsample(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                         const aLevel:TPasLLMInt32):TPasLLMFloatDynamicArray;
       // Only the requested slot runs through the shared decoder and its final readout.
       function Decode(const aSlots:TPasLLMFloatDynamicArray;
                       const aSource:TPasLLMDeFormerSource):TPasLLMFloatDynamicArray;
       // The padded spectrum fixes the number of attention positions.
       function Analyze(const aInput:TPasLLMAudioSamples;const aStart:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
      public
       // The model accepts a local release checkpoint and caller-owned execution resources.
       constructor Create(const aFileName:string;const aPool:TPasMP=nil;const aBackend:TPasLLMBackendGPU=nil);
       // The device and pool can be released after this instance.
       destructor Destroy; override;
       // Short inputs are padded and the last window ends exactly on the last sample.
       function Separate(const aInput:TPasLLMAudioSamples;const aSelection:TPasLLMDeFormerSelection=DeFormerAll;
                         const aOverlap:TPasLLMDouble=0.5):TPasLLMDeFormerStems;
       property OnTrace:TPasLLMDeFormerTrace read fTrace write fTrace;
       property OnProgress:TPasLLMDeFormerProgress read fProgress write fProgress;
     end;

implementation

uses Math,PasLLM.Audio.Resample,PasLLM.Arch.HTDemucs.Spectrum;

// The padded length is an integer number of STFT hops.
const pi=Double(System.pi);
      PaddedSamples=(DeFormerFrames-1)*HTDemucsHop;
      PanelBins=16;

// The cumulative band edges round upward and the odd padding sample goes on the right.
procedure Layout(var aLevel:TPasLLMDeFormerLevel;const aBins:TPasLLMInt32);
var Index,First,Last:TPasLLMInt32;
    Band:PPasLLMDeFormerBand;
begin
 aLevel.Inputs:=aBins;
 aLevel.Outputs:=0;
 First:=0;
 for Index:=0 to DeFormerBands-1 do begin

  // The cutoffs are 17.5 and 56.7 percent of the input grid.
  case Index of
   0:begin
    Last:=((175*aBins)+999) div 1000;
   end;
   1:begin
    Last:=((567*aBins)+999) div 1000;
   end;
   else begin
    Last:=aBins;
   end;
  end;

  // Low frequencies retain their resolution, with strides of four and sixteen above them.
  Band:=@aLevel.Bands[Index];
  Band^.First:=First;
  Band^.Count:=Last-First;
  Band^.Start:=aLevel.Outputs;
  Band^.Stride:=1 shl (Index*2);
  Band^.Kernel:=DeFormerKernel(Index);
  Band^.Bins:=((Band^.Count+Band^.Stride)-1) div Band^.Stride;
  Band^.Padding:=((((Band^.Bins-1)*Band^.Stride)+Band^.Kernel)-Band^.Count) div 2;
  inc(aLevel.Outputs,Band^.Bins);
  First:=Last;

 end;
end;

// One group spans every time step and channel of a single frequency bin.
procedure GroupNorm(var aData:TPasLLMFloatDynamicArray;const aScale,aBias:TPasLLMFloatDynamicArray);
var Width,Count,Base,Index,Channel:TPasLLMInt32;
    Sum:TPasLLMDouble;
    Mean,Inverse:TPasLLMFloat;
    Value:PPasLLMFloat;
begin
 Width:=length(aScale);
 Count:=Width*DeFormerFrames;
 Base:=0;
 while Base<length(aData) do begin

  // Centered squares avoid loss of precision for quiet bins.
  Sum:=0.0;
  for Index:=0 to Count-1 do begin
   Sum:=Sum+aData[Base+Index];
  end;
  Mean:=Sum/Count;
  Sum:=0.0;
  for Index:=0 to Count-1 do begin
   Sum:=Sum+sqr(aData[Base+Index]-Mean);
  end;
  Inverse:=1.0/sqrt((Sum/Count)+TPasLLMDouble(1e-5));

  // Affine parameters repeat for each time step.
  for Index:=0 to DeFormerFrames-1 do begin
   for Channel:=0 to Width-1 do begin
    Value:=@aData[Base];
    Value^:=(((Value^-Mean)*Inverse)*aScale[Channel])+aBias[Channel];
    inc(Base);
   end;
  end;

 end;
end;

// Each channel has one three-tap temporal filter, with zeros beyond the current frequency row.
function Depthwise(const aData,aWeight,aBias:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Row,Frame,Width,Index,Channel:TPasLLMInt32;
    Value:TPasLLMFloat;
begin
 Width:=length(aBias);
 result:=nil;
 SetLength(result,length(aData));
 for Row:=0 to (length(aData) div Width)-1 do begin
  Frame:=Row mod DeFormerFrames;
  for Channel:=0 to Width-1 do begin
   Index:=(Row*Width)+Channel;
   Value:=aBias[Channel]+(aData[Index]*aWeight[(Channel*3)+1]);
   if Frame>0 then begin
    Value:=Value+(aData[Index-Width]*aWeight[Channel*3]);
   end;
   if Frame<(DeFormerFrames-1) then begin
    Value:=Value+(aData[Index+Width]*aWeight[(Channel*3)+2]);
   end;
   result[Index]:=Value;
  end;
 end;
end;

{ TPasLLMDeFormer }

// The caller retains the pool and GPU backend for the lifetime of the separator.
constructor TPasLLMDeFormer.Create(const aFileName:string;const aPool:TPasMP;const aBackend:TPasLLMBackendGPU);
var Index,Bins:TPasLLMInt32;
    Level:PPasLLMDeFormerLevel;
begin
 inherited Create;
 fLayers:=TPasLLMDeFormerLayers.Create(aFileName,aPool,aBackend);
 SetLength(fLevels,fLayers.Levels);
 Bins:=HTDemucsBins+1;
 for Index:=0 to length(fLevels)-1 do begin
  Level:=@fLevels[Index];
  Layout(Level^,Bins);
  Bins:=Level^.Outputs;
 end;
end;

// The layers own all persistent model and device storage.
destructor TPasLLMDeFormer.Destroy;
begin
 FreeAndNil(fLayers);
 inherited Destroy;
end;

// The trace is synchronous so callers can sample large tensors without retaining copies.
procedure TPasLLMDeFormer.Trace(const aName:string;const aData:TPasLLMFloatDynamicArray);
begin
 if assigned(fTrace) then begin
  fTrace(aName,aData);
 end;
end;

// The expanded channels split into a signal and a sigmoid gate before the depthwise filter.
procedure TPasLLMDeFormer.Gate(const aName:string;var aData:TPasLLMFloatDynamicArray;const aWidth:TPasLLMInt32);
var Hidden,Rows:TPasLLMInt32;
    Row,Index,Base:TPasLLMSizeInt;
    Band:TPasLLMDeFormerBand;
    Normalized,Expanded,Gated,Filtered:TPasLLMFloatDynamicArray;
    Value:PPasLLMFloat;
begin

 // The residual stays intact while the branch operates on normalized features.
 Hidden:=aWidth div 4;
 Rows:=length(aData) div aWidth;
 Normalized:=copy(aData);
 GroupNorm(Normalized,fLayers.Tensor(aName+'.norm_in.weight',aWidth),fLayers.Tensor(aName+'.norm_in.bias',aWidth));
 Band.First:=0;
 Band.Count:=Rows div DeFormerFrames;
 Band.Bins:=Band.Count;
 Band.Start:=0;
 Band.Kernel:=1;
 Band.Stride:=1;
 Band.Padding:=0;
 Expanded:=Convolve(aName+'.expand',Normalized,Band,aWidth,2*Hidden,3);
 Normalized:=nil;

 // Each gate modulates the matching channel of the first half.
 SetLength(Gated,Rows*Hidden);
 for Row:=0 to Rows-1 do begin
  Base:=(Row*Hidden)*2;
  for Index:=0 to Hidden-1 do begin
   Gated[(Row*Hidden)+Index]:=Expanded[Base+Index]/(1.0+exp(-Expanded[(Base+Hidden)+Index]));
  end;
 end;
 Expanded:=nil;

 // A second normalization precedes the SiLU activation and pointwise projection.
 Filtered:=Depthwise(Gated,fLayers.Tensor(aName+'.depthwise.weight',3*Hidden),
                     fLayers.Tensor(aName+'.depthwise.bias',Hidden));
 GroupNorm(Filtered,fLayers.Tensor(aName+'.norm_hidden.weight',Hidden),
           fLayers.Tensor(aName+'.norm_hidden.bias',Hidden));
 for Index:=0 to length(Filtered)-1 do begin
  Value:=@Filtered[Index];
  Value^:=Value^/(1.0+exp(-Value^));
 end;
 SetLength(Normalized,length(aData));
 fLayers.Project(aName+'.project',pointer(Filtered),pointer(Normalized),Rows,Hidden,aWidth);
 for Index:=0 to length(aData)-1 do begin
  Value:=@aData[Index];
  Value^:=Value^+Normalized[Index];
 end;

end;

// The same panel layout covers strided frequency filters, time gates and the square merge kernel.
function TPasLLMDeFormer.Convolve(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                                  const aBand:TPasLLMDeFormerBand;
                                  const aIn,aOut,aTime:TPasLLMInt32):TPasLLMFloatDynamicArray;
var First,Count,Depth,Bin,Tap,Time,Frame,SourceBin,SourceFrame,Source,Target:TPasLLMInt32;
    Panel:TPasLLMFloatDynamicArray;
begin

 // Each row contains an entire neighborhood, with channels contiguous within each tap.
 Depth:=(aBand.Kernel*aTime)*aIn;
 SetLength(Panel,(min(PanelBins,aBand.Bins)*DeFormerFrames)*Depth);
 result:=nil;
 SetLength(result,(aBand.Bins*DeFormerFrames)*aOut);
 First:=0;
 while First<aBand.Bins do begin

  // Empty taps remain zero at the edges of each band and each time sequence.
  Count:=min(PanelBins,aBand.Bins-First);
  FillChar(Panel[0],((Count*DeFormerFrames)*Depth)*4,#0);
  for Bin:=0 to Count-1 do begin
   for Tap:=0 to aBand.Kernel-1 do begin
    SourceBin:=(((First+Bin)*aBand.Stride)+Tap)-aBand.Padding;
    if (SourceBin>=0) and (SourceBin<aBand.Count) then begin
     for Time:=0 to aTime-1 do begin
      SourceFrame:=Time-(aTime div 2);
      Source:=((((aBand.First+SourceBin)*DeFormerFrames)+SourceFrame)*aIn);
      Target:=((Bin*DeFormerFrames)*Depth)+(((Tap*aTime)+Time)*aIn);
      for Frame:=0 to DeFormerFrames-1 do begin
       if (SourceFrame>=0) and (SourceFrame<DeFormerFrames) then begin
        Move(aInput[Source],Panel[Target],aIn*4);
       end;
       inc(SourceFrame);
       inc(Source,aIn);
       inc(Target,Depth);
      end;
     end;
    end;
   end;
  end;

  // A projection applies every output filter to the same neighborhood.
  fLayers.Project(aName,pointer(Panel),@result[(First*DeFormerFrames)*aOut],Count*DeFormerFrames,Depth,aOut);
  inc(First,Count);

 end;

end;

// The skip holds the concatenated activated bands before the final two-dimensional convolution.
function TPasLLMDeFormer.Encode(const aInput:TPasLLMFloatDynamicArray;
                                const aLevel:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Level:PPasLLMDeFormerLevel;
    Band:PPasLLMDeFormerBand;
    Merge:TPasLLMDeFormerBand;
    Index,Layer,Inputs,Outputs:TPasLLMInt32;
    Name,Prefix:string;
    Features:TPasLLMFloatDynamicArray;
begin

 // Each frequency range has its own time stack, deepest in the low band.
 Level:=@fLevels[aLevel];
 Inputs:=fLayers.Channels(aLevel);
 Outputs:=fLayers.Channels(aLevel+1);
 Name:='encoder.'+IntToStr(aLevel);
 SetLength(Level^.Skip,(Level^.Outputs*DeFormerFrames)*Outputs);
 for Index:=0 to DeFormerBands-1 do begin
  Band:=@Level^.Bands[Index];
  Features:=Convolve((Name+'.band_convs.')+IntToStr(Index),aInput,Band^,Inputs,Outputs,1);
  Prefix:=((Name+'.band_mixers.')+IntToStr(Index))+'.layers.';
  for Layer:=0 to (DeFormerBands-Index)-1 do begin
   Gate(Prefix+IntToStr(Layer),Features,Outputs);
  end;
  DeFormerGELU(Features);
  Move(Features[0],Level^.Skip[(Band^.Start*DeFormerFrames)*Outputs],length(Features)*4);
 end;
 Trace(Name+'.skip',Level^.Skip);

 // The merge sees the adjacent bands as a single frequency grid.
 Merge.First:=0;
 Merge.Count:=Level^.Outputs;
 Merge.Start:=0;
 Merge.Bins:=Level^.Outputs;
 Merge.Stride:=1;
 Merge.Kernel:=3;
 Merge.Padding:=1;
 result:=Convolve(Name+'.merge',Level^.Skip,Merge,Outputs,Outputs,3);
 Trace(Name,result);

end;

// One frequency row holds all slots. Transposition changes the joint sequence from time to frequency.
procedure FrequencyRows(const aLayers:TPasLLMDeFormerLayers;const aName:string;
                        var aData:TPasLLMFloatDynamicArray;const aBins,aWidth:TPasLLMInt32);
// A small time block bounds the additional memory during both transposes.
const BlockFrames=8;
var First,Count:TPasLLMInt32;
    Panel:TPasLLMFloatDynamicArray;

 // The inverse permutation places each updated vector at its original time position.
 procedure Transfer(const aReverse:boolean);
 var Bin,Frame,Slot,Source,Target:TPasLLMInt32;
 begin
  for Bin:=0 to aBins-1 do begin
   for Slot:=0 to DeFormerSources-1 do begin
    Source:=((((Bin*DeFormerSources)+Slot)*DeFormerFrames)+First)*aWidth;
    Target:=((Slot*aBins)+Bin)*aWidth;
    for Frame:=0 to Count-1 do begin
     if aReverse then begin
      Move(Panel[Target],aData[Source],aWidth*4);
     end else begin
      Move(aData[Source],Panel[Target],aWidth*4);
     end;
     inc(Source,aWidth);
     inc(Target,(DeFormerSources*aBins)*aWidth);
    end;
   end;
  end;
 end;

begin
 First:=0;
 while First<DeFormerFrames do begin
  Count:=min(BlockFrames,DeFormerFrames-First);
  SetLength(Panel,((Count*DeFormerSources)*aBins)*aWidth);
  Transfer(false);
  aLayers.Transform(aName+'.freq_attn',aName+'.mlp',Panel,aWidth,DeFormerSources,aBins);
  Transfer(true);
  inc(First,Count);
 end;
end;

// The learned embedding identifies every slot before joint time and frequency attention.
function TPasLLMDeFormer.DeMix(const aInput:TPasLLMFloatDynamicArray):TPasLLMFloatDynamicArray;
var Bins,Channels,Width,Stride,Layer:TPasLLMInt32;
    Bin,Slot,Frame,Index,Source,Target:TPasLLMSizeInt;
    Embedding,Panel:TPasLLMFloatDynamicArray;
    Name:string;
begin

 // A single linear projection produces the twelve vectors for each time-frequency position.
 Bins:=fLevels[length(fLevels)-1].Outputs;
 Channels:=fLayers.Channels(length(fLevels));
 Width:=fLayers.Width;
 Stride:=DeFormerSources*Width;
 Embedding:=fLayers.Tensor('bottleneck.embed',Stride);
 result:=nil;
 SetLength(result,(Bins*DeFormerFrames)*Stride);
 fLayers.Project('bottleneck.expand',pointer(aInput),pointer(result),Bins*DeFormerFrames,Channels,Stride);

 // The storage order for axial blocks is bin, slot, frame, channel.
 SetLength(Panel,DeFormerFrames*Stride);
 for Bin:=0 to Bins-1 do begin
  Target:=(Bin*DeFormerFrames)*Stride;
  Move(result[Target],Panel[0],length(Panel)*4);
  for Slot:=0 to DeFormerSources-1 do begin
   for Frame:=0 to DeFormerFrames-1 do begin
    Source:=(Frame*Stride)+(Slot*Width);
    for Index:=0 to Width-1 do begin
     result[Target]:=Panel[Source+Index]+Embedding[(Slot*Width)+Index];
     inc(Target);
    end;
   end;
  end;
 end;

 // All slots participate, even when only one source is requested.
 for Layer:=0 to fLayers.Blocks-1 do begin
  Name:='bottleneck.blocks.'+IntToStr(Layer);
  fLayers.Transform(Name+'.time_attn','',result,Width,DeFormerSources,DeFormerFrames);
  FrequencyRows(fLayers,Name,result,Bins,Width);
  Trace(Name,result);
 end;

end;

// The two input streams share an attention sequence before the per-frame channel projection.
function TPasLLMDeFormer.Fuse(const aName:string;const aInput,aSkip:TPasLLMFloatDynamicArray;
                              const aWidth:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Streams,Panel:TPasLLMFloatDynamicArray;
    Plane,Bin,Offset,Frame,Source,Target:TPasLLMInt32;
begin

 // The decoder precedes its skip at each frequency bin.
 Plane:=DeFormerFrames*aWidth;
 SetLength(Streams,2*length(aInput));
 for Bin:=0 to (length(aInput) div Plane)-1 do begin
  Offset:=Bin*Plane;
  Move(aInput[Offset],Streams[Offset*2],Plane*4);
  Move(aSkip[Offset],Streams[(Offset*2)+Plane],Plane*4);
 end;
 fLayers.Transform(aName+'.attn',aName+'.mlp',Streams,aWidth,2,DeFormerFrames);

 // Interleaving the two streams by frame gives one vector of twice the model width.
 SetLength(Panel,Plane*2);
 for Bin:=0 to (length(aInput) div Plane)-1 do begin
  Target:=(Bin*Plane)*2;
  Move(Streams[Target],Panel[0],length(Panel)*4);
  for Frame:=0 to DeFormerFrames-1 do begin
   Source:=Frame*aWidth;
   Move(Panel[Source],Streams[Target],aWidth*4);
   Move(Panel[Source+Plane],Streams[Target+aWidth],aWidth*4);
   inc(Target,aWidth*2);
  end;
 end;
 result:=nil;
 SetLength(result,length(aInput));
 fLayers.Project(aName+'.proj',pointer(Streams),pointer(result),length(result) div aWidth,2*aWidth,aWidth);

end;

// Transposed convolution overlaps low-frequency taps and crops the higher bands at their padded edges.
function TPasLLMDeFormer.Upsample(const aName:string;const aInput:TPasLLMFloatDynamicArray;
                                  const aLevel:TPasLLMInt32):TPasLLMFloatDynamicArray;
var Level:PPasLLMDeFormerLevel;
    Band:PPasLLMDeFormerBand;
    Index,Inputs,Outputs,Width,Bin,Frame,Tap,Channel,Position,Source,Target:TPasLLMInt32;
    Panel,Bias:TPasLLMFloatDynamicArray;
    Name:string;
    Value:PPasLLMFloat;
begin

 // One input position predicts a complete kernel of output vectors.
 Level:=@fLevels[aLevel];
 Inputs:=fLayers.Channels(aLevel+1);
 Outputs:=fLayers.Channels(aLevel);
 result:=nil;
 SetLength(result,(Level^.Inputs*DeFormerFrames)*Outputs);
 for Index:=0 to DeFormerBands-1 do begin
  Band:=@Level^.Bands[Index];
  Name:=(aName+'.band_convs.')+IntToStr(Index);
  Width:=Outputs*Band^.Kernel;
  SetLength(Panel,(Band^.Bins*DeFormerFrames)*Width);
  Bias:=fLayers.Tensor(Name+'.bias',Outputs);
  fLayers.Project(Name,@aInput[(Band^.Start*DeFormerFrames)*Inputs],pointer(Panel),
                  Band^.Bins*DeFormerFrames,Inputs,Width,false);

  // The bias belongs to the output position, including positions shared by several taps.
  for Bin:=0 to Band^.Count-1 do begin
   Target:=((Band^.First+Bin)*DeFormerFrames)*Outputs;
   for Frame:=0 to DeFormerFrames-1 do begin
    Move(Bias[0],result[Target],Outputs*4);
    inc(Target,Outputs);
   end;
  end;

  // Trimming each band independently preserves the exact frequency boundaries.
  for Bin:=0 to Band^.Bins-1 do begin
   for Tap:=0 to Band^.Kernel-1 do begin
    Position:=((Bin*Band^.Stride)+Tap)-Band^.Padding;
    if (Position>=0) and (Position<Band^.Count) then begin
     Source:=((Bin*DeFormerFrames)*Width)+(Tap*Outputs);
     Target:=((Band^.First+Position)*DeFormerFrames)*Outputs;
     for Frame:=0 to DeFormerFrames-1 do begin
      for Channel:=0 to Outputs-1 do begin
       Value:=@result[Target+Channel];
       Value^:=Value^+Panel[Source+Channel];
      end;
      inc(Source,Width);
      inc(Target,Outputs);
     end;
    end;
   end;
  end;

 end;

end;

// The shared contraction and source-specific affine map recover the deepest decoder width.
function TPasLLMDeFormer.Decode(const aSlots:TPasLLMFloatDynamicArray;
                                const aSource:TPasLLMDeFormerSource):TPasLLMFloatDynamicArray;
var Bins,Plane,Channels,Row,Channel,Index,Level,Base:TPasLLMInt32;
    Data,Scale,Shift,Stream:TPasLLMFloatDynamicArray;
    Name,LabelName:string;
    Value:PPasLLMFloat;
begin

 // Only one source at a time occupies the decoder workspace.
 LabelName:=DeFormerNames[aSource];
 Bins:=fLevels[length(fLevels)-1].Outputs;
 Plane:=DeFormerFrames*fLayers.Width;
 Channels:=fLayers.Channels(length(fLevels));
 SetLength(Data,Bins*Plane);
 for Index:=0 to Bins-1 do begin
  Move(aSlots[((Index*DeFormerSources)+ord(aSource))*Plane],Data[Index*Plane],Plane*4);
 end;
 SetLength(Stream,(Bins*DeFormerFrames)*Channels);
 fLayers.Project('bottleneck.contract',pointer(Data),pointer(Stream),Bins*DeFormerFrames,fLayers.Width,Channels);
 Data:=nil;

 // Every time-frequency vector receives the same per-source scale and shift.
 Scale:=fLayers.Tensor('bottleneck.affine_scale',DeFormerSources*Channels);
 Shift:=fLayers.Tensor('bottleneck.affine_shift',DeFormerSources*Channels);
 Base:=ord(aSource)*Channels;
 for Row:=0 to (Bins*DeFormerFrames)-1 do begin
  for Channel:=0 to Channels-1 do begin
   Value:=@Stream[(Row*Channels)+Channel];
   Value^:=(Value^*Scale[Base+Channel])+Shift[Base+Channel];
  end;
 end;
 Trace(LabelName+'.latent',Stream);

 // The final upsampler has a different set of filters for every source.
 for Index:=0 to length(fLevels)-1 do begin
  Level:=(length(fLevels)-1)-Index;
  Stream:=Fuse('fusions.'+IntToStr(Index),Stream,fLevels[Level].Skip,fLayers.Channels(Level+1));
  Trace((LabelName+'.fusion.')+IntToStr(Index),Stream);
  Name:='upsamplers.'+IntToStr(Index);
  if Level=0 then begin
   Name:=(Name+'.slots.')+IntToStr(ord(aSource));
  end;
  Stream:=Upsample(Name,Stream,Level);
  Trace((LabelName+'.up.')+IntToStr(Index),Stream);
 end;
 result:=PasLLMInverseRectangularSTFT4096(Stream);

end;

// The STFT reflects the already padded waveform at both ends.
function TPasLLMDeFormer.Analyze(const aInput:TPasLLMAudioSamples;const aStart:TPasLLMSizeInt):TPasLLMFloatDynamicArray;
var Padded,Data:TPasLLMFloatDynamicArray;
    Count,Index:TPasLLMInt32;
begin

 // Padding to the next whole hop also covers inputs shorter than four seconds.
 Count:=min(TPasLLMSizeInt(DeFormerSamples),aInput.Frames-aStart);
 SetLength(Padded,2*PaddedSamples);
 Move(aInput.Samples[aStart],Padded[0],Count*4);
 Move(aInput.Samples[aInput.Frames+aStart],Padded[PaddedSamples],Count*4);
 Data:=PasLLMRectangularSTFT4096(Padded);
 Trace('stft',Data);

 // Each level records its skip for the subsequent decoder passes.
 for Index:=0 to length(fLevels)-1 do begin
  Data:=Encode(Data,Index);
 end;
 result:=DeMix(Data);

end;

// Resampling may round a stereo plane one frame short or long. Both planes start at sample zero.
function OriginalRate(const aInput:TPasLLMAudioSamples;const aRate:TPasLLMInt32;
                      const aFrames:TPasLLMSizeInt):TPasLLMAudioSamples;
var Converted:TPasLLMAudioSamples;
    Count:TPasLLMSizeInt;
begin
 if aInput.SampleRate=aRate then begin
  result:=aInput;
  exit;
 end;
 Converted:=PasLLMAudioResample(aInput,aRate);
 result.SampleRate:=aRate;
 result.Channels:=2;
 result.Frames:=aFrames;
 result.Samples:=nil;
 SetLength(result.Samples,2*aFrames);
 Count:=min(aFrames,Converted.Frames);
 if Count>0 then begin
  Move(Converted.Samples[0],result.Samples[0],Count*4);
  Move(Converted.Samples[Converted.Frames],result.Samples[aFrames],Count*4);
 end;
end;

// The floored periodic Hann window and accumulated weights preserve the first and last samples.
function TPasLLMDeFormer.Separate(const aInput:TPasLLMAudioSamples;const aSelection:TPasLLMDeFormerSelection;
                                  const aOverlap:TPasLLMDouble):TPasLLMDeFormerStems;
var Audio:TPasLLMAudioSamples;
    Stem:PPasLLMAudioSamples;
    Source:TPasLLMDeFormerSource;
    Channel,Index,Level:TPasLLMInt32;
    Start,Count,Hop,Frame:TPasLLMSizeInt;
    Window,Envelope,Slots,Wave:TPasLLMFloatDynamicArray;
    Value:PPasLLMFloat;
begin

 // Mono recordings supply the same samples to both analysis channels.
 aInput.Validate;
 if ((aInput.Frames=0) or (aInput.Channels>2)) or (aSelection=[]) then begin
  raise EArgumentException.Create('DeFormer needs mono or stereo audio and at least one source');
 end;
 if IsNan(aOverlap) or ((aOverlap<0.0) or (aOverlap>=1.0)) then begin
  raise EArgumentException.Create('Overlap must be in [0,1)');
 end;
 Audio:=aInput;
 if Audio.Channels=1 then begin
  Audio:=PasLLMAudioRemix(Audio,2);
 end;
 if Audio.SampleRate<>DeFormerSampleRate then begin
  Audio:=PasLLMAudioResample(Audio,DeFormerSampleRate);
  if Audio.Frames=0 then begin
   raise EArgumentException.Create('Input is shorter than one sample at 44100 Hz');
  end;
 end;

 // Accumulators cover only the requested outputs and exclude the analysis padding.
 for Source:=low(TPasLLMDeFormerSource) to high(TPasLLMDeFormerSource) do begin
  Stem:=@result[Source];
  Stem^.Samples:=nil;
  Stem^.Channels:=0;
  Stem^.Frames:=0;
  Stem^.SampleRate:=0;
  if Source in aSelection then begin
   Stem^.Channels:=2;
   Stem^.Frames:=Audio.Frames;
   Stem^.SampleRate:=DeFormerSampleRate;
   SetLength(Stem^.Samples,2*Audio.Frames);
  end;
 end;
 SetLength(Envelope,Audio.Frames);
 SetLength(Window,DeFormerSamples);
 for Index:=0 to DeFormerSamples-1 do begin
  Window[Index]:=max(TPasLLMDouble(0.01),0.5-(0.5*cos(((2.0*pi)*Index)/DeFormerSamples)));
 end;

 // The final window can overlap its predecessor more than the nominal fraction.
 Hop:=max(1,round(DeFormerSamples*(1.0-aOverlap)));
 Start:=0;
 repeat
  Count:=min(TPasLLMSizeInt(DeFormerSamples),Audio.Frames-Start);
  try
   Slots:=Analyze(Audio,Start);
   for Source:=low(TPasLLMDeFormerSource) to high(TPasLLMDeFormerSource) do begin
    if Source in aSelection then begin
     Stem:=@result[Source];
     Wave:=Decode(Slots,Source);
     for Channel:=0 to 1 do begin
      for Index:=0 to Count-1 do begin
       Value:=@Stem^.Samples[((Channel*Audio.Frames)+Start)+Index];
       Value^:=Value^+(Window[Index]*Wave[(Channel*PaddedSamples)+Index]);
      end;
     end;
    end;
   end;
  finally
   Slots:=nil;
   for Level:=0 to length(fLevels)-1 do begin
    fLevels[Level].Skip:=nil;
   end;
  end;

  // Every slot uses the same realized overlap at each frame.
  for Index:=0 to Count-1 do begin
   Value:=@Envelope[Start+Index];
   Value^:=Value^+Window[Index];
  end;
  if assigned(fProgress) then begin
   fProgress(Start+Count,Audio.Frames);
  end;
  if (Start+Count)>=Audio.Frames then begin
   break;
  end;
  Start:=min(Start+Hop,Audio.Frames-DeFormerSamples);
 until false;

 // Normalization precedes resampling so the stems line up with the original recording.
 for Source:=low(TPasLLMDeFormerSource) to high(TPasLLMDeFormerSource) do begin
  if Source in aSelection then begin
   Stem:=@result[Source];
   for Channel:=0 to 1 do begin
    for Frame:=0 to Audio.Frames-1 do begin
     Value:=@Stem^.Samples[(Channel*Audio.Frames)+Frame];
     Value^:=Value^/Envelope[Frame];
    end;
   end;
   Stem^:=OriginalRate(Stem^,aInput.SampleRate,aInput.Frames);
  end;
 end;

end;

end.
